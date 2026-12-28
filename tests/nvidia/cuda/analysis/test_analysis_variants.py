"""Analysis APIs for inputs the CLI cannot construct."""

from pathlib import Path

import pytest

from tests.nvidia.cuda.analysis._contracts import _working_set_bytes
from tilefoundry import analysis as tilefoundry_analysis
from tilefoundry import cli, inspection
from tilefoundry.analysis import reach
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, types
from tilefoundry_nvidia import cuda

PLACED = Path(__file__).parents[1] / "analysis"


def _report(module, *, analysis=("memory",)) -> dict:
    result = tilefoundry_analysis.analyze(*tilefoundry_analysis.check_program(module, module.entry_function()), analysis=analysis)
    data = inspection.report_data(
        module=result.module,
        function=result.function,
        analyses=result.analyses,
        topology=result.topology,
        executed=result.executed,
        metadata_types=result.metadata_types,
    )
    return data


@pytest.mark.parametrize("precision", (tilefoundry_analysis.Precision.UPPER_BOUND,))
def test_working_set_overflow_reported(
    precision: tilefoundry_analysis.Precision,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reach, "counted_precision", lambda items: precision)
    data = _report(cli.load_authored_ir(f"{PLACED / 'hand_checked.py'}:CapacityExceeded"))
    memory = data["functions"][0]["function_records"]["memory"]
    used = _working_set_bytes(memory)
    capacity = 1_048_576
    category = (
        "errors"
        if precision in (tilefoundry_analysis.Precision.EXACT, tilefoundry_analysis.Precision.LOWER_BOUND)
        else "advisories"
    )

    assert (used, capacity, used * 100 / capacity) == (1_572_864, 1_048_576, 150.0)
    diagnosis = [
        "l2 working set 1.50MiB at the first iteration of a 1-unit wave exceeds capacity 1.00MiB"
    ]
    assert memory["errors"] == ["rmem peak 1.50MiB exceeds capacity 256.00KiB"] + (
        diagnosis if category == "errors" else []
    )
    assert memory["advisories"] == (diagnosis if category == "advisories" else [])


def test_check_program_rejects_unbound_loop_start():
    source = Path(__file__).with_name("Inputs") / "symbolic_loop_start.py"
    module = cli.load_authored_ir(f"{source}:SymbolicStart")

    with pytest.raises(valuation.SpecializationError, match=r"still states \['chunks'\] as ranges"):
        tilefoundry_analysis.check_program(module, module.entry_function())


def test_body_budget_counts_definitions_instead_of_module_instances():
    inputs = Path(__file__).parents[1] / "Inputs" / "analysis"
    sizes = []
    for count in (3, 28):
        module = cli.load_authored_ir(f"{inputs / f'scaled_child_stack_{count}.py'}:Stack")
        entry = module.entry_function()
        checked, _ = tilefoundry_analysis.check_program(module, entry)
        functions = tuple(context.function for context in valuation.collect_functions(checked).values())
        size = sum(len(core.collect_exprs(function.body)) for function in functions)
        with pytest.raises(tilefoundry_analysis.Error, match="derived body nodes.*node budget"):
            tilefoundry_analysis.check_program(module, entry, budget=size - 1)
        sizes.append(size)
    assert sizes[0] == sizes[1]


def test_check_program_rejects_a_recursive_callee_in_raw_ir():
    held = types.TensorType.from_shape((4,), expr.DType.f32)
    parameter = expr.Var("x", type=held)
    helper_ref = core.FunctionRef((), "helper")
    recursive = expr.Call(helper_ref, (parameter,), type=held)
    helper = core.Function.from_parts(
        name="helper", params=(parameter,), body=recursive, return_type=held
    )
    entry = core.Function.from_parts(
        name="root", params=(parameter,), body=expr.Call(helper_ref, (parameter,), type=held),
        return_type=held,
    )
    module = core.Module("Recursive", (helper, entry), "root", target=cuda.Target("nvidia.h200_sxm"))
    with pytest.raises(expr.VerifyError, match="recursive call path through 'root/helper/helper'"):
        tilefoundry_analysis.check_program(module, entry)
