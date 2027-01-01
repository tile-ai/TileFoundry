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
    (("build %s:Root --dim n=1", "build %s:Root --dim n=2"), 2),
    (("build %s:Root", "build %s:Other"), 2),
    (("build %s:Root", "execute %s:Root %s:Reference"), 1),
    (("execute %s:Root %s:Reference --dim n=1", "execute %s:Root %s:Reference --dim n=2"), 1),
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


def test_lowering_keeps_dimensions_even_when_renderings_match(monkeypatch):
    subject = SimpleNamespace(entry="run", entry_function=lambda: None)
    calls = []

    def check(module, _entry, *, dims):
        calls.append(dims["n"])
        return module, None

    monkeypatch.setattr(common.inspection, "as_script", lambda _: "identical rendering")
    monkeypatch.setattr(common.analysis, "check_program", check)
    monkeypatch.setattr(common.analysis, "analyze", lambda *_args, **_kwargs: [len(calls)])
    monkeypatch.setattr(common, "finalize", lambda result: result)
    subject.resolve_target = lambda: SimpleNamespace(
        resolve=lambda *_: SimpleNamespace(analyses=("memory",)),
    )
    with _program_cache.scope():
        first = common._lower_for_build(subject, dims={"n": 4})
        other = common._lower_for_build(subject, dims={"n": 8})
        repeated = common._lower_for_build(subject, dims={"n": 4})
    assert (first, other, repeated) == ([1], [2], [1])
    assert calls == [4, 8]
