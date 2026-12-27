"""Inspection printer: what the emitted source carries besides the program.

The program text itself round-trips on every corpus model. What has no such witness is
the material around it — an opt-in type annotation, the binding label the emitted
left-hand side carries, and the target header, whose value must rebuild the
*same* Target when the emitted source is executed — and the values that layout and
mesh sugar in a lowered program stand for, which must load back unchanged.
"""

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, reload, special
from tilefoundry import analysis, cli, inspection, passes, target, utils
from tilefoundry.dsl import *
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr
from tilefoundry.schedule import finalize
from tilefoundry_nvidia.cuda import target as cuda_target

FIXTURES = Path(__file__).parents[1] / "fixtures"
PLACED = FIXTURES / "placed"
RMSNORM = f"{PLACED / 'rmsnorm.py'}:RmsnormModule"


class ProviderTarget(cuda_target.Target):
    name = "tests.printer.cuda"


@dataclass(frozen=True)
class ExtendedCudaArchitecture(cuda_target.Architecture):
    thirteenth_field: int


class PythonPrinterCase(Case):
    """A program checked by the source the printer emits for it."""


@case
class TypesAreOptInComments(PythonPrinterCase):
    path: Path = PLACED / "rmsnorm.py"

    def guard(self, state, problems):
        fn = state.entry_function()
        canonical = inspection.as_script(fn)
        annotated = inspection.as_script(fn, options=inspection.PythonPrintOptions(show_types=True))

        assert canonical != annotated
        assert "# Tensor[" in annotated

        assert all(
            line.split("# Tensor[")[0].strip()
            for line in annotated.splitlines()
            if "# Tensor[" in line
        )


@case
class TupleParametersRoundTrip(PythonPrinterCase):
    """A tuple parameter prints its ``Tuple[...]`` annotation, so the source loads again."""

    path: Path = Path(__file__).parents[1] / "fixtures" / "evaluator" / "nested_tuple_call.py"

    def guard(self, state, problems):
        printed = inspection.as_script(state)
        assert "pair: Tuple[" in printed
        assert inspection.as_script(reload(printed, state.name)) == printed


CASES = special(PythonPrinterCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_python_printer_case(case: PythonPrinterCase) -> None:
    check_case(case)


def _rebuild(rendered: utils.PythonExpr):
    source = "\n".join([*rendered.imports, f"result = {rendered.text}"])
    namespace: dict = {}
    exec(compile(source, "<emitted>", "exec"), namespace)
    return namespace["result"]


def test_installed_target_prints_constructor():
    installed = cuda_target.Target("nvidia.h200_sxm")
    rendered = installed.to_python()

    assert rendered == utils.PythonExpr(
        imports=("from tilefoundry_nvidia import cuda",),
        text='cuda.Target("nvidia.h200_sxm")',
    )
    assert _rebuild(rendered) == installed


def test_hardware_values_keep_added_fields():
    installed = cuda_target.Target("nvidia.h200_sxm")
    architecture = ExtendedCudaArchitecture(
        **{
            field.name: getattr(installed.architecture, field.name)
            for field in fields(installed.architecture)
        },
        thirteenth_field=13,
    )
    tgt = cuda_target.Target(
        architecture=architecture,
        device=replace(installed.device, name="h200_custom", sm_count=64),
    )
    rendered = tgt.to_python()

    assert "thirteenth_field=13" in rendered.text
    assert rendered.imports == (
        "from tests.nvidia.cuda.inspection.test_python_printer import ExtendedCudaArchitecture",
        "from tilefoundry.ir.expr import DType",
        "from tilefoundry_nvidia.cuda import Device, Target",
    )
    rebuilt = _rebuild(rendered)
    assert rebuilt == tgt
    assert rebuilt.architecture.thirteenth_field == 13


def test_external_cuda_target_keeps_provider():
    function = cli.load_authored_ir(RMSNORM).entry_function()
    target.register(ProviderTarget)
    tgt = ProviderTarget("nvidia.h200_sxm")
    module = core.Module("external", (function,), function.name, target=tgt)
    canonical = inspection.as_script(module)

    assert "from tests.nvidia.cuda.inspection.test_python_printer import ProviderTarget" in canonical
    assert "from tilefoundry_nvidia.cuda.target import Target" not in canonical
    rebuilt = reload(canonical, "external")
    assert type(rebuilt.target) is ProviderTarget
    assert rebuilt.target == tgt


def test_printer_emits_provider_expression():
    class UninterpretableTarget(target.Target):
        name = "tests.printer.uninterpretable"

        def to_python(self) -> utils.PythonExpr:
            return utils.PythonExpr(("from nobody import unknown",), "unknown !!!")

    function = cli.load_authored_ir(RMSNORM).entry_function()
    canonical = inspection.as_script(
        core.Module(
            "uninterpretable",
            (function,),
            function.name,
            target=UninterpretableTarget(),
        )
    )

    assert "from nobody import unknown" in canonical
    assert '@module(entry="rmsnorm", target=unknown !!!)' in canonical


def _lowered(source: str) -> core.Module:
    module = cli.load_authored_ir(source)
    entry = module.entry_function()
    if isinstance(entry, core.PrimFunction):
        return passes.default_pipeline(module).run(module)
    checked = analysis.check_program(module, entry)
    return finalize(analysis.analyze(*checked, analysis=("memory", "sync")))


def _difference(a, b, path: str) -> str | None:
    """Where *a* and *b* first differ in the fields equality compares, each Var by name and type."""
    if a is b:
        return None
    if type(a) is not type(b):
        return path
    if isinstance(a, expr.Var):
        if a.name != b.name:
            return path
        pairs = [(".type", a.type, b.type)]
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return path
        pairs = [(f"[{index}]", x, y) for index, (x, y) in enumerate(zip(a, b))]
    elif isinstance(a, expr.Op):
        pairs = [
            (f".{param.name}", getattr(a, param.name, None), getattr(b, param.name, None))
            for param in expr.parameters_of(type(a))
            if param.kind == "attribute"
        ]
    elif is_dataclass(a) and not isinstance(a, type):
        pairs = [
            (f".{field.name}", getattr(a, field.name), getattr(b, field.name))
            for field in fields(a)
            if field.compare
        ]
    else:
        return None if a == b else path
    for step, x, y in pairs:
        if (found := _difference(x, y, path + step)) is not None:
            return found
    return None


@pytest.mark.parametrize(
    "source",
    [
        str(FIXTURES / "codegen" / "relabelled_head.py"),
        str(FIXTURES / "codegen" / "two_copy_launches.py"),
        f"{FIXTURES / 'ops' / 'elementwise_mesh_cuts.py'}:Elementwise",
    ],
    ids=["mesh_slice", "broadcast_layout", "stated_stride_split"],
)
def test_lowered_sugar_loads_back_as_the_same_value(source: str) -> None:
    """Layout and mesh sugar stands only for a value it loads back as.

    See [inspection §2.3](docs/spec/inspection.md#23-dsl-text-forms).
    """
    lowered = _lowered(source)
    printed = inspection.as_script(lowered)
    loaded = reload(printed, lowered.name)

    assert inspection.as_script(loaded) == printed
    before, after = (
        {ref: context.function for ref, context in valuation.collect_functions(module).items()}
        for module in (lowered, loaded)
    )
    assert before.keys() == after.keys()
    for ref, function in before.items():
        assert _difference(function, after[ref], str(ref)) is None
