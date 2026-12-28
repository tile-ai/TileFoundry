"""JIT misses on callee body changes and hits across independent loads."""

from dataclasses import replace
from pathlib import Path

import pytest

from tilefoundry import cli, jit
from tilefoundry.target import cpu

FIXTURES = Path(__file__).parents[1] / "Inputs" / "logical"
SIBLINGS = f"{Path(__file__).parents[1] / 'inspection/sibling_call.py'}:_Siblings"
ROOTED = f"{FIXTURES / 'callee_dim.py'}:Rooted"


@pytest.fixture(autouse=True)
def isolated_jit_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "tilefoundry.compiler.jit_cache.compile",
        lambda *_args, **_kwargs: object(),
    )
    jit.cache_clear()
    yield
    jit.cache_clear()


def test_jit_misses_when_sibling_body_changes() -> None:
    original = cli.load_authored_ir(SIBLINGS)
    callee, caller = original.functions
    changed_callee = replace(callee, body=callee.params[0])
    changed = replace(original, functions=(changed_callee, caller))

    first = jit(original)
    second = jit(changed)

    assert first is not second
    assert jit.cache_info()["size"] == 2


def test_jit_misses_when_child_body_changes() -> None:
    original = cli.load_authored_ir(ROOTED)
    child = original.children["child"]
    callee = child.entry_function()
    changed_child = replace(child, functions=(replace(callee, body=callee.params[0]),))
    changed = replace(original, children={**original.children, "child": changed_child})

    first = jit(original)
    second = jit(changed)

    assert first is not second
    assert jit.cache_info()["size"] == 2


def test_jit_hits_when_the_same_source_is_reloaded() -> None:
    original = cli.load_authored_ir(SIBLINGS)
    reloaded = cli.load_authored_ir(SIBLINGS)
    assert original is not reloaded

    first = jit(original)
    assert jit.cache_info()["size"] == 1
    second = jit(reloaded)

    assert first is second
    assert jit.cache_info()["size"] == 1


def test_jit_rejects_bad_arguments() -> None:
    """Raw Python, authored string Targets, and unexpected kwargs all raise."""

    def raw_fn(a):
        return a

    with pytest.raises(TypeError, match="expected Function or Module"):
        jit(raw_fn, target=cpu.Target())

    fn = cli.load_authored_ir(SIBLINGS).entry_function()
    with pytest.raises(TypeError, match="Target instance, not a string"):
        jit(fn, target="vulkan")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        jit(fn, target=cpu.Target(), foo=1)
