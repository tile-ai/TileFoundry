"""NVIDIA inspection, canonical TIR, and named tree inputs share one parser runner."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.core._corpus import case
from tests.core.parser._parser_case import ParserCase, check_parser_case, unique_parser_cases
from tilefoundry import cli, parser, verifier
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, tir
from tilefoundry_nvidia import cuda

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _child(mod: core.Module, name: str) -> core.Module:
    return mod.children[name]


@case
class ContextTree(ParserCase):
    path: Path = FIXTURES / "logical/module_context.py"
    name: str | None = "ContextTree"

    def guard(self, state, problems):
        problems.run("root context", self.root_context, state.rebuilt)
        problems.run("child contexts", self.child_contexts, state.rebuilt)
        problems.run("empty child entry", self.empty_child_entry, state.printed, state.rebuilt)

    def root_context(self, rebuilt):
        context = cli.load_namespace(str(self.path))[0]
        assert isinstance(rebuilt, core.Module)
        assert rebuilt.name == "ContextTree"
        assert rebuilt.entry == "forward"
        assert rebuilt.target == cuda.Target("nvidia.h200_sxm")
        assert rebuilt.topologies == (context["CONTEXT_CTA"], context["CONTEXT_WARP"])

        assert [fn.name for fn in rebuilt.functions] == ["spare", "forward"]
        assert rebuilt.entry_function().name == "forward"

    def child_contexts(self, rebuilt):
        context = cli.load_namespace(str(self.path))[0]
        assert sorted(rebuilt.children) == [
            "inherits",
            "nominates_nothing",
            "replaces",
            "topology_free",
        ]
        assert _child(rebuilt, "inherits").entry == "step"
        assert _child(rebuilt, "replaces").entry_function().name == "step"

        inherits = _child(rebuilt, "inherits")
        assert inherits.target is None
        assert inherits.topologies is None
        assert valuation.collect_functions(rebuilt)[core.FunctionRef(("inherits",), "step")].target == cuda.Target("nvidia.h200_sxm")
        assert valuation.collect_functions(rebuilt)[core.FunctionRef(("inherits",), "step")].topologies == (
            context["CONTEXT_CTA"],
            context["CONTEXT_WARP"],
        )

        replaces = _child(rebuilt, "replaces")
        assert replaces.topologies == (context["CONTEXT_THREAD"],)
        assert replaces.effective_topologies() == (context["CONTEXT_THREAD"],)

        topology_free = _child(rebuilt, "topology_free")
        assert topology_free.topologies == ()
        assert topology_free.effective_topologies() == ()

    def empty_child_entry(self, printed, rebuilt):
        assert "@module()\nclass nominates_nothing:" in printed
        assert 'entry="None"' not in printed
        assert _child(rebuilt, "nominates_nothing").entry is None


@dataclass(frozen=True)
class ScaledParent(ParserCase):
    def guard(self, state, problems):
        problems.run("scaled common", self.scaled_common, state.ir, state.rebuilt)
        problems.run("scaled calls", self.scaled_calls, state.rebuilt)

    def scaled_common(self, ir, rebuilt):
        assert tuple(rebuilt.children) == tuple(ir.children)
        slots = tuple(rebuilt.children.values())
        for key, slot in rebuilt.children.items():
            assert isinstance(slot, tuple) == isinstance(ir.children[key], tuple)
            assert len(core.instances(slot)) == len(core.instances(ir.children[key]))
            assert all(element is core.instances(slots[0])[0] for element in core.instances(slot))
        original_calls = [
            node for node in core.collect_exprs(ir.entry_function().body) if isinstance(node, expr.Call)
        ]
        restored_calls = [
            node for node in core.collect_exprs(rebuilt.entry_function().body) if isinstance(node, expr.Call)
        ]
        assert len(restored_calls) == len(original_calls)


@case
class PairedScaledParent(ScaledParent):
    path: Path = FIXTURES / "shapes/scaled_modules.py"
    name: str | None = "PairedScaledParent"

    def scaled_calls(self, rebuilt):
        restored_calls = [
            node for node in core.collect_exprs(rebuilt.entry_function().body) if isinstance(node, expr.Call)
        ]
        targets = [node.target for node in restored_calls if isinstance(node.target, core.FunctionRef)]
        assert targets == [core.FunctionRef((key,), None) for key in rebuilt.children]


@case
class StackedScaledParent(ScaledParent):
    path: Path = FIXTURES / "shapes/scaled_modules.py"
    name: str | None = "StackedScaledParent"

    def scaled_calls(self, rebuilt):
        restored_calls = [
            node for node in core.collect_exprs(rebuilt.entry_function().body) if isinstance(node, expr.Call)
        ]
        (call,) = (node for node in restored_calls if isinstance(node.target, core.FunctionRef))
        assert call.target.path[0] == "layers" and isinstance(rebuilt.children["layers"], tuple)


INDEXED_CALLS = FIXTURES / "scaffold/tir_indexed_calls.py"
INDEXED_LAUNCH = FIXTURES / "scaffold/tir_indexed_launch.py"


def _evaluates(function):
    """The top-level Evaluate statements of *function*, in source order."""
    return [stmt for stmt in function.body.body if isinstance(stmt, core.Evaluate)]


@case
class IndexedCalls(ParserCase):
    """Named TIR calls pick instances by constant index, or by run-time index on one definition."""

    path: Path = INDEXED_CALLS
    name: str | None = "Root"
    prints: tuple[str, ...] = ("a.layers[2].run(x)", "a.layers[i].run(x)", "a.mixed[1].run(x)")

    def guard(self, state, problems):
        for module in (state.ir, state.rebuilt):
            main = module.entry_function()
            x, i = main.params
            calls = {stmt.callable.path: stmt for stmt in _evaluates(main)}
            assert set(calls) == {("a", "layers", 2), ("a", "layers", None), ("a", "mixed", 1)}
            assert all(stmt.callable.name == "run" for stmt in calls.values())
            dynamic = calls["a", "layers", None]
            assert dynamic.callable.indices(dynamic.args) == (i,)
            assert dynamic.callable.arguments(dynamic.args) == (x,)
            for path in (("a", "layers", 2), ("a", "mixed", 1)):
                assert calls[path].callable.indices(calls[path].args) == ()
                assert calls[path].callable.arguments(calls[path].args) == (x,)
            stack = module.children["a"]
            assert core.resolve(module, calls["a", "layers", 2].callable)[1] is stack.children["layers"][2].lookup("run")
            assert core.resolve(module, dynamic.callable)[1] is stack.children["layers"][0].lookup("run")
            other = core.resolve(module, calls["a", "mixed", 1].callable)
            assert other[0] is stack.children["mixed"][1] and other[0] is not stack.children["mixed"][0]


@case
class IndexedLaunch(ParserCase):
    """Constant-index launches resolve to the definitions of the chosen instances."""

    path: Path = INDEXED_LAUNCH
    name: str | None = "Root"
    prints: tuple[str, ...] = ("launch(layers[0].run, x", "launch(layers[1].run, x")

    def guard(self, state, problems):
        for module in (state.ir, state.rebuilt):
            refs = [stmt.args[0] for stmt in _evaluates(module.entry_function())]
            assert refs == [core.FunctionRef(("layers", 0), "run"), core.FunctionRef(("layers", 1), "run")]
            scale, shift = module.children["layers"]
            chosen = [core.resolve(module, ref)[1] for ref in refs]
            assert chosen == [scale.lookup("run"), shift.lookup("run")]
            assert chosen[0] is not chosen[1]
        host = module.entry_function()
        dynamic = core.Evaluate(
            tir.launch.Launch(), (core.FunctionRef(("layers", None), "run"), *_evaluates(host)[0].args[1:])
        )
        with pytest.raises(expr.VerifyError, match="a launch index must be a constant"):
            verifier.verify_prim_function(core.PrimFunction(
                "host", host.params, core.Sequential((dynamic,)), target=host.target
            ))


@pytest.mark.parametrize(
    ("source", "old", "new", "refused"),
    [
        (INDEXED_LAUNCH, "host(x: Tensor[(8,), \"f32\"]):\n        launch(layers[0].run",
         "host(x: Tensor[(8,), \"f32\"], i: Tensor[(), \"i32\"]):\n        launch(layers[i].run",
         "a launch index must be a constant"),
        (INDEXED_CALLS, "a.mixed[1].run(x)", "a.mixed[i].run(x)", "variable index requires the same definition"),
        (INDEXED_CALLS, "a.layers[2].run(x)", "a.layers[True].run(x)", "index must be an integer scalar"),
        (INDEXED_CALLS, "a.layers[2].run(x)", "a.layers[0.5].run(x)", "index must be an integer scalar"),
        (INDEXED_CALLS, "a.layers[2].run(x)", "a.layers[-1].run(x)", "index -1 out of range for N=3"),
        (INDEXED_CALLS, "a.layers[2].run(x)", "a.layers[3].run(x)", r"'a\.layers\.3\.run'.*index 3 out of range for N=3"),
        (INDEXED_LAUNCH, "launch(layers[0].run", "launch(layers[2].run", r"'layers\.2\.run'.*index 2 out of range for N=2"),
        (INDEXED_LAUNCH, "launch(layers[0].run", "launch(layers[0].step", r"'layers\.0\.step' must resolve to exactly one function"),
        (INDEXED_LAUNCH, "launch(layers[0].run", "launch(layers", r"'layers': name the function to call"),
        (
            INDEXED_CALLS,
            "mixed = ModuleList((Leaf, Other))\n\n    @prim_func(target=CUDA)\n    def run(x: Tensor[(8,), \"f32\"]):\n        pass",
            "mixed = ModuleList((Leaf, Other))\n\n    @prim_func(target=CUDA)\n    def run(x: Tensor[(8,), \"f32\"]):\n        layers(x)",
            "ModuleList slot 'layers' must be indexed before calling",
        ),
        (
            INDEXED_CALLS,
            ("CUDA = cuda.Target(\"nvidia.h200_sxm\")\n", "        a.mixed[1].run(x)"),
            (
                "CUDA = cuda.Target(\"nvidia.h200_sxm\")\nlater = T.copy\n",
                "        later(x)\n\n    @prim_func(target=CUDA)\n    def later(x: Tensor[(8,), \"f32\"]):\n        pass",
            ),
            "'later' is declared later in @module 'Root'; declare it before use",
        ),
    ],
    ids=[
        "dynamic-launch", "mixed-dynamic", "bool", "float", "negative", "past-end", "launch-past-end",
        "launch-missing", "launch-bare-slot", "unindexed-slot", "later-declaration",
    ],
)
def test_indexed_reference_refusals(tmp_path, source, old, new, refused):
    olds, news = (old, new) if isinstance(old, tuple) else ((old,), (new,))
    text = source.read_text()
    for before, after in zip(olds, news, strict=True):
        assert text.count(before) == 1
        text = text.replace(before, after)
    path = tmp_path / source.name
    path.write_text(text)
    with pytest.raises(parser.ParseError, match=refused):
        cli.load_authored_ir(f"{path}:Root")


NAMED = (
    ContextTree(),
    ParserCase(path=FIXTURES / "logical/gqa_static.py", name="static_online_attend"),
    PairedScaledParent(),
    StackedScaledParent(),
    ParserCase(path=FIXTURES / "scaffold/tir_dispatch.py", name="Root"),
    ParserCase(
        path=FIXTURES / "scaffold/tir_launches.py",
        name="Root",
        prints=("launch(child.run,",),
    ),
    IndexedCalls(),
    IndexedLaunch(),
)
CASES = NAMED
CASES = unique_parser_cases(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_parser_case(case: ParserCase) -> None:
    check_parser_case(case)
