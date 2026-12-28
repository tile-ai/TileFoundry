"""Program-local reuse must preserve independent graphs and native ownership."""

import copyreg
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import isl
import pytest

from tests import _program_cache, common
from tilefoundry.ir import expr


@dataclass
class _Graph:
    values: list
    aliases: tuple
    attributes: object


def test_reuse_isolates_mutations_and_preserves_aliases():
    calls = []

    def compute():
        calls.append(True)
        values = [isl.map("{[i]->[j]:j=i+1}")]
        return _Graph(values, (values,), MappingProxyType({"values": values, "dtype": expr.DType.bool}))

    registry = copyreg.dispatch_table.copy()
    with _program_cache.scope():
        first = _program_cache.reuse(lambda: "same", compute)
        first.values.append("changed")
        second = _program_cache.reuse(lambda: "same", compute)
        assert len(second.values) == 1
        assert second.aliases[0] is second.values
        assert second.attributes["values"] is second.values
        assert second.attributes["dtype"] is expr.DType.bool
        assert second.values[0] is not first.values[0]
        assert second.values[0].is_equal(isl.map("{[i]->[j]:j=i+1}"))
        second.values.clear()
        third = _program_cache.reuse(lambda: "same", compute)
        assert len(third.values) == 1
        assert len(calls) == 1
    assert copyreg.dispatch_table == registry
    with _program_cache.scope():
        assert len(_program_cache.reuse(lambda: "same", compute).values) == 1
    assert len(calls) == 2


def test_reuse_separates_keys_and_does_not_cache_failures():
    calls = []

    def compute():
        calls.append(True)
        if len(calls) == 1:
            raise ValueError("failed work")
        return [len(calls)]

    with _program_cache.scope():
        with pytest.raises(ValueError, match="failed work"):
            _program_cache.reuse(lambda: ("source", None), compute)
        assert _program_cache.reuse(lambda: ("source", None), compute) == [2]
        assert _program_cache.reuse(lambda: ("source", ()), compute) == [3]


def test_reuse_does_not_make_keys_outside_a_program():
    def key():
        raise AssertionError("ordinary unit tests do not use program reuse")

    values = []
    assert _program_cache.reuse(key, lambda: values) is values


@pytest.mark.parametrize(("runs", "expected"), [
    (("analyze %s:Root --dim n=1", "analyze %s:Root --dim n=2"), 2),
    (("analyze %s:Root", "analyze %s:Other"), 2),
    (("lower %s:Root --contracts", "execute %s:Root %s:Reference"), 1),
    (("tilefoundry analyze %s:Root", "tilefoundry analyze %s:Root"), 2),
])
def test_program_admits_only_repeated_work(runs, expected):
    calls = []

    def compute():
        calls.append(True)
        return []

    with common._program_scope(runs):
        _program_cache.reuse(lambda: "work", compute)
        _program_cache.reuse(lambda: "work", compute)
    assert len(calls) == expected


def test_analysis_keeps_dimensions_even_when_renderings_match(monkeypatch):
    subject = SimpleNamespace(entry="run")
    calls = []

    def analyze(module, _function, **_options):
        calls.append(True)
        return SimpleNamespace(module=module, ordinal=len(calls))

    monkeypatch.setattr(common.inspection, "as_script", lambda _: "identical rendering")
    monkeypatch.setattr(common.analysis, "analyze", analyze)
    with _program_cache.scope():
        first = common._analyzed((subject, None), ("memory",), dims={"n": 4})
        other = common._analyzed((subject, None), ("memory",), dims={"n": 8})
        repeated = common._analyzed((subject, None), ("memory",), dims={"n": 4})
    assert (first.ordinal, other.ordinal, repeated.ordinal) == (1, 2, 1)
    assert len(calls) == 2


def test_argument_load_invalidates_rewritten_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "raw_cache_input.py"
    path.write_text("first")
    calls = []

    def load(uri):
        calls.append(uri)
        return [path.read_text()]

    monkeypatch.setattr(_program_cache.cli, "load_authored_ir", load)
    uri = f"{path}:Root"
    with common._program_scope((f"as_script {uri}", f"verify {uri}")):
        assert _program_cache.load_argument(uri) == ["first"]
        assert _program_cache.load_argument(uri) == ["first"]
        assert len(calls) == 1
        path.write_text("second")
        assert _program_cache.load_argument(uri) == ["second"]
        assert len(calls) == 2
        assert _program_cache.load_argument(f"{path}:Other") == ["second"]
        assert len(calls) == 3


def test_argument_load_does_not_cache_failures(tmp_path, monkeypatch):
    path = tmp_path / "raw_cache_input.py"
    path.write_text("input")
    calls = []

    def load(_uri):
        calls.append(True)
        if len(calls) == 1:
            raise ValueError("authoring failed")
        return ["valid"]

    monkeypatch.setattr(_program_cache.cli, "load_authored_ir", load)
    with _program_cache.scope(load_only=True):
        with pytest.raises(ValueError, match="authoring failed"):
            _program_cache.load_argument(str(path))
        assert _program_cache.load_argument(str(path)) == ["valid"]
    assert len(calls) == 2


def test_argument_load_hits_return_independent_graphs(tmp_path, monkeypatch):
    path = tmp_path / "raw_cache_input.py"
    path.write_text("input")
    calls = []

    def load(_uri):
        calls.append(True)
        values = ["clean"]
        return _Graph(values, (values,), MappingProxyType({"values": values}))

    monkeypatch.setattr(_program_cache.cli, "load_authored_ir", load)
    with _program_cache.scope(load_only=True):
        first = _program_cache.load_argument(str(path))
        first.values.append("changed")
        second = _program_cache.load_argument(str(path))
        assert second.values == ["clean"]
        second.values.clear()
        third = _program_cache.load_argument(str(path))
        assert third.values == ["clean"]
        assert third.values is third.aliases[0] is third.attributes["values"]
        assert len(calls) == 1
