"""Physical placement, semantic aliases, and call-boundary proofs."""

from pathlib import Path

import pytest

from tilefoundry import analysis, cli, verifier
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import nn, sharding, tensor
from tilefoundry.schedule import finalize

ANALYSIS = Path(__file__).parents[1] / "Inputs" / "analysis"


def test_sequential_carries() -> None:
    """An insert slice keeps its address through sequential carry loops."""
    state = cli.load_authored_ir(str(Path(__file__).parents[1] / "Inputs/logical/sequential_carries.py"))
    result = analysis.analyze(*analysis.check_program(state, state.entry_function()), analysis=("memory", "sync"))
    inserts = [
        value
        for value in core.collect_exprs(result.function.body)
        if isinstance(value, expr.Call) and isinstance(value.target, tensor.InsertSlice)
    ]
    assert len(inserts) == 3
    values = {
        value.value: value
        for value in expr.get_metadata(result.function, analysis.AllocationSummaryMetadata).values
    }
    for insert in inserts:
        memory = expr.get_metadata(insert, analysis.MemoryMetadata)
        link = next(
            alias
            for alias in values[core.SSAValue(insert)].aliases
            if alias.kind is analysis.AliasKind.INSERT_SLICE
        )
        assert link.relation.relation.is_identity()
        assert link.target.expr is insert.args[0]
        assert memory.buffer_bytes is None and memory.offsets == ()
    verifier.verify_module(finalize(result))



def test_stages_share_addresses() -> None:
    """Values on different GPUs do not contend: the Reshard's source and result share an address."""
    state = cli.load_authored_ir(f"{Path(__file__).parents[1] / "analysis/Inputs/pipeline_cuda.py"}:Pipeline")
    result = analysis.analyze(*analysis.check_program(state, state.entry_function()), analysis=("memory",))
    calls = [value for value in core.collect_exprs(result.function.body) if isinstance(value, expr.Call)]
    first_stage = next(value for value in calls if isinstance(value.target, nn.MatMul))
    reshard = next(value for value in calls if isinstance(value.target, sharding.Reshard))
    held, moved = (expr.get_metadata(value, analysis.MemoryMetadata) for value in (first_stage, reshard))
    assert held.offsets == moved.offsets == (384,)



@pytest.mark.parametrize("later_use", (False, True), ids=("dead-actual", "live-actual"))
def test_fresh_return_reuses_only_dead_actual(later_use) -> None:
    state = cli.load_authored_ir(str(Path(__file__).parents[1] / f"Inputs/logical/fresh_return_{int(later_use)}.py"))
    result = analysis.analyze(*analysis.check_program(state, state.entry_function()), analysis="memory")
    call = next(
        value
        for value in core.collect_exprs(result.function.body)
        if isinstance(value, expr.Call) and isinstance(value.target, core.FunctionRef)
    )
    actual = expr.get_metadata(call.args[0], analysis.MemoryMetadata)
    returned = expr.get_metadata(call, analysis.MemoryMetadata)
    assert actual.offsets and returned.offsets
    assert (returned.offsets == actual.offsets) is (not later_use)
    assert returned.buffer_bytes == actual.buffer_bytes == 32
    summary = expr.get_metadata(result.function, analysis.AllocationSummaryMetadata)
    values = {value.value: value for value in summary.values}
    assert (
        analysis.AllocationSummaryMetadata(tuple(values.values())).root(values[core.SSAValue(call)])
        is analysis.AllocationSummaryMetadata(tuple(values.values())).root(
            values[core.SSAValue(call.args[0])]
        )
    ) is (not later_use)



def test_dynamic_selection() -> None:
    """A captured dynamic view pins both possible leaves without enabling reuse."""
    state = cli.load_authored_ir(f"{ANALYSIS / "dynamic_selection.py"}:DynamicSelection")
    result = analysis.analyze(
        *analysis.check_program(state, state.entry_function()),
        analysis="memory",
    )
    selected = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call) and isinstance(node.target, tensor.TupleGetItem)
    )
    first, second = selected.args[0].elements
    consumer = next(
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call)
        and len(node.args) == 2
        and all(isinstance(arg, core.MeshRegion) for arg in node.args)
    )
    records = [expr.get_metadata(value, analysis.MemoryMetadata) for value in (first, second, consumer)]
    assert all(record.buffer_bytes == 8 and len(record.offsets) == 1 for record in records)
    spans = sorted(
        (record.offsets[0], record.offsets[0] + record.buffer_bytes) for record in records
    )
    assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
    moved = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
    assert moved.peak_for("smem").peak_bytes == 40
    lifetimes = {life.value: life for life in moved.lifetimes}
    output = lifetimes[core.SSAValue(consumer)]
    assert all(
        lifetimes[core.SSAValue(leaf)].last_used_at < output.defined_at for leaf in (first, second)
    )
    assert expr.get_metadata(selected, analysis.MemoryMetadata).buffer_bytes is None
    assert not expr.get_metadata(selected, analysis.MemoryMetadata).offsets
    summary = expr.get_metadata(result.function, analysis.AllocationSummaryMetadata)
    by_value = {value.value: value for value in summary.values}
    assert not by_value[core.SSAValue(consumer)].aliases
    assert core.SSAValue(selected) not in by_value
    liveness = expr.get_metadata(result.function, analysis.LivenessMetadata)
    for index in range(len(selected.args[0].elements)):
        assert (
            liveness.interval_of(core.SSAValue(selected.args[0], index)).last_used_at
            == liveness.timeline_end
        )
    for region in consumer.args:
        assert by_value.get(core.SSAValue(region)) is None
        assert all(by_value.get(core.SSAValue(param)) is None for param in region.params)
    allocated = by_value[core.SSAValue(consumer)]
    assert all(
        summary.root(allocated) is not summary.root(core.SSAValue(leaf)) for leaf in (first, second)
    )
