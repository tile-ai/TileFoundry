"""Exported ownership and communication of an authored CP child's backward."""

from __future__ import annotations

from examples.qwen3_training import facts, policies
from tests.nvidia.cuda.fixtures.hir import kcp_vjp
from tilefoundry import analysis
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import tensor
from tilefoundry.passes.transforms import differentiate

PARTICIPANTS = (0, 1, 2, 3)
GROUPS = {0: (0, 1), 1: (0, 1), 2: (2, 3), 3: (2, 3)}
EXPECTED_PEAK = {"none": 32, "layer": 32}
"""Persistent x, do, y, dx total 16 B; the live intermediate set adds 16 B."""


def assert_authored_order_peak(found: facts.Facts, rank: int, expected: int) -> None:
    """Independently replay one rank's authored allocations and last consumers."""
    events: dict[int, list[int]] = {}
    order = {node.id: index for index, node in enumerate(found.nodes)}
    for value in found.values:
        if value.rank != rank:
            continue
        start = -1 if value.producer < 0 else order[value.producer]
        end = len(order) if value.persistent else max(
            (order[consumer] for consumer in value.consumers), default=start
        )
        events.setdefault(start, []).append(value.bytes)
        events.setdefault(max(start, end), []).append(-value.bytes)
    held = peak = 0
    for point in sorted(events):
        for change in sorted(events[point], reverse=True):
            held += change
            peak = max(peak, held)
    assert peak == expected == facts.program_peaks(found.nodes, found.values)[rank]


def training(recompute: str, *, transpose: bool = False, compact: bool = False):
    step = kcp_vjp.training(recompute, transpose=transpose, compact=compact)
    checked, function = analysis.check_program(step, step.entry_function(), budget=10000)
    memory = analysis.analyze(checked, function, analysis="memory")
    compute = analysis.analyze(checked, function, analysis="compute-cost")
    assert expr.get_metadata(memory.function, analysis.RegionMemoryMetadata) is not None
    assert expr.get_metadata(compute.function, analysis.ComputeCostMetadata) is not None
    return step, facts.facts(step, kcp_vjp.CONFIG, recompute)


def gathers(found: facts.Facts, name: str, phase: str) -> list[facts.Node]:
    return [
        node
        for node in found.nodes
        if node.rank in PARTICIPANTS
        and node.kind == "all_gather"
        and node.phase == phase
        and f"/{name}/" in node.name
    ]


def value_from(found: facts.Facts, node: facts.Node) -> facts.Value:
    (value,) = (
        value
        for value in found.values
        if value.rank == node.rank and value.producer == node.id
    )
    return value


def node_named(found: facts.Facts, rank: int, name: str, phase: str) -> facts.Node:
    (node,) = (
        node
        for node in found.nodes
        if node.rank == rank and node.phase == phase and node.name.endswith("/" + name)
    )
    return node


def test_custom_backward_exports_authored_all_gathers() -> None:
    step, found = training("none")
    assert step.entry_function().name == "step"
    assert [node.rank for node in gathers(found, "hm_all", "f")] == list(PARTICIPANTS)
    assert [node.rank for node in gathers(found, "dhm_all", "b")] == list(PARTICIPANTS)
    assert not any(node.kind == "reduce_scatter" for node in found.nodes)

    for rank in PARTICIPANTS:
        summary = node_named(found, rank, "hm", "f")
        forward_gather = gathers(found, "hm_all", "f")[rank]
        forward_recur = next(
            node for node in found.nodes if node.rank == rank and node.op == "Recur"
        )
        backward_summary = next(
            node
            for node in found.nodes
            if node.rank == rank and node.op == "BackwardSummary"
        )
        backward_gather = gathers(found, "dhm_all", "b")[rank]
        backward_recur = next(
            node
            for node in found.nodes
            if node.rank == rank and node.op == "BackwardRecur"
        )

        assert forward_gather.bytes == 4
        assert backward_gather.bytes == 4
        assert forward_gather.group == backward_gather.group == GROUPS[rank]
        assert forward_gather.deps == (summary.id,)
        assert backward_gather.deps == (backward_summary.id,)
        assert forward_gather.id in forward_recur.deps
        assert backward_gather.id in backward_recur.deps

        hm = value_from(found, summary)
        dhm = value_from(found, backward_summary)
        hm_all = value_from(found, forward_gather)
        dhm_all = value_from(found, backward_gather)
        assert (hm.bytes, hm.consumers) == (4, (forward_gather.id,))
        assert (dhm.bytes, dhm.consumers) == (4, (backward_gather.id,))
        assert (hm_all.bytes, hm_all.consumers) == (8, (forward_recur.id, backward_recur.id))
        assert (dhm_all.bytes, dhm_all.consumers) == (8, (backward_recur.id,))
        assert node_named(found, rank, "dhm", "b").id == backward_summary.id

        x = next(value for value in found.values if value.rank == rank and value.name == "x")
        cotangent = next(value for value in found.values if value.rank == rank and value.name == "do")
        assert x.persistent and cotangent.persistent
        assert backward_recur.id in x.consumers
        assert backward_recur.id in cotangent.consumers
        assert not hm.persistent and not dhm.persistent
        assert not hm_all.persistent and not dhm_all.persistent
        assert_authored_order_peak(found, rank, EXPECTED_PEAK["none"])


def test_recompute_exports_one_backward_regather() -> None:
    _, retained = training("none")
    _, recomputed = training("layer")
    assert len(gathers(retained, "hm_all", "f")) == len(PARTICIPANTS)
    assert not gathers(retained, "hm_all", "b")
    assert not any(node.op == "Summary" and node.phase == "b" for node in retained.nodes)
    assert len(gathers(recomputed, "hm_all", "f")) == len(PARTICIPANTS)
    assert len(gathers(recomputed, "hm_all", "b")) == len(PARTICIPANTS)
    assert len(gathers(recomputed, "dhm_all", "b")) == len(PARTICIPANTS)

    for rank in PARTICIPANTS:
        regenerated = node_named(recomputed, rank, "hm", "b")
        regather = next(node for node in gathers(recomputed, "hm_all", "b") if node.rank == rank)
        backward_recur = next(
            node
            for node in recomputed.nodes
            if node.rank == rank and node.op == "BackwardRecur"
        )
        assert regather.deps == (regenerated.id,)
        assert regather.id in backward_recur.deps
        saved = value_from(recomputed, regather)
        assert saved.bytes == 8
        assert saved.consumers == (backward_recur.id,)
        assert_authored_order_peak(recomputed, rank, EXPECTED_PEAK["layer"])

    assert facts.program_peaks(retained.nodes, retained.values)[0] == EXPECTED_PEAK["none"]
    assert sum(node.flops for node in retained.nodes if node.rank == 0) == 4
    assert sum(node.flops for node in recomputed.nodes if node.rank == 0) == 5


def test_consumer_only_recompute_does_not_regather() -> None:
    forward, backward = differentiate.differentiate(
        kcp_vjp.ConsumerCPAttention, wrt=("x",), recompute=("ConsumerCPAttention:recur",)
    )
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all"]
    assert len(collect_custom(backward, kcp_vjp.Recur)) == 1
    assert not collect_custom(backward, kcp_vjp.Summary)


def test_unrequested_consumer_selector_preserves_retained_backward() -> None:
    forward, backward = differentiate.differentiate(
        kcp_vjp.CPAttention, wrt=("x",), recompute=("CPAttention:recur",)
    )
    assert [row.name for row in differentiate.saved_values(forward)] == ["x", "hm_all"]
    assert not collect_custom(backward, kcp_vjp.Recur)
    assert not collect_custom(backward, kcp_vjp.Summary)


def test_exported_steps_respect_applicable_ordering_policies() -> None:
    for recompute in ("none", "layer"):
        _, found = training(recompute)
        assert all(node.rank in PARTICIPANTS for node in found.nodes)
        for name in ("program", "prefetch", "comm_first"):
            policies.check(found, policies.POLICIES[name](found), name)


def test_saved_views_share_actual_backing_storage() -> None:
    forward, backward = differentiate.differentiate(kcp_vjp.SavedViews, wrt=("x",))
    assert all(row.buffer is None for row in differentiate.saved_values(forward))
    assert not collect_custom(backward, tensor.Reshape)
    checked, function = analysis.check_program(forward, forward.entry_function(), budget=10000)
    result = analysis.analyze(checked, function, analysis="memory")
    summary = expr.get_metadata(result.function, analysis.AllocationSummaryMetadata)
    assert summary is not None
    values = {
        value.value: value
        for value in summary.values
        if isinstance(value.value.expr, expr.Call)
        and isinstance(value.value.expr.target, tensor.Reshape)
    }
    assert len(values) == 2
    assert len({summary.root(value) for value in values.values()}) == 1
    liveness = expr.get_metadata(result.function, analysis.LivenessMetadata)
    assert len({liveness.interval_of(key).last_used_at for key in values}) == 1
    roots = {summary.root(summary.by_value[key]) for key in values}
    assert len(roots) == 1
    members = [value for value in summary.values if summary.root(value) in roots]
    assert {summary.by_value[key] for key in values} <= set(members)
    assert all(value.bytes == 4 for value in members)
    assert sum(summary.by_value[key].bytes for key in values) == 8

    checked, function = analysis.check_program(backward, backward.entry_function(), budget=10000)
    result = analysis.analyze(checked, function, analysis="memory")
    summary = expr.get_metadata(result.function, analysis.AllocationSummaryMetadata)
    saved_param = result.function.params[-1]
    saved = summary.by_value[core.SSAValue(saved_param)]
    assert [saved.lifetime.last_used_at, saved.bytes, saved.lifetime.persistent] == [3, 4, True]
    reads = [
        value for value in summary.values
        if isinstance(value.value.expr, expr.Call) and isinstance(value.value.expr.target, tensor.TupleGetItem)
        and value.value.expr.args[0] is saved_param
    ]
    assert len(reads) == 2
    assert [summary.root(value).value for value in reads] == [
        core.SSAValue(saved_param, index) for index in range(2)
    ]
    assert all(value.bytes == 4 for value in reads)
    liveness = expr.get_metadata(result.function, analysis.LivenessMetadata)
    for value in reads:
        events = [use.at for use in liveness.uses if use.value == value.value and not use.synthetic]
        assert events
        assert value.lifetime.last_used_at == max(events)
    assert {value.lifetime.last_used_at for value in reads} == {8}


def collect_custom(module, op_type):
    return [
        value
        for each in core.module_definition_order(module)
        for function in each.functions
        for value in core.collect_exprs(function.body)
        if isinstance(value, expr.Call) and isinstance(value.target, op_type)
    ]


def test_compact_save_releases_gathered_state_before_backward() -> None:
    _, found = training("none", compact=True)
    assert [node.rank for node in gathers(found, "hm_all", "f")] == list(PARTICIPANTS)
    assert [node.rank for node in gathers(found, "dhm_all", "b")] == list(PARTICIPANTS)
    assert not gathers(found, "hm_all", "b")

    for rank in PARTICIPANTS:
        forward_gather = next(node for node in gathers(found, "hm_all", "f") if node.rank == rank)
        compress = next(node for node in found.nodes if node.rank == rank and node.op == "CompressH0")
        expand = next(node for node in found.nodes if node.rank == rank and node.op == "ExpandH0")
        backward_recur = next(
            node for node in found.nodes if node.rank == rank and node.op == "BackwardRecur"
        )
        hm_all = value_from(found, forward_gather)
        h0 = value_from(found, compress)
        hm_rebuilt = value_from(found, expand)
        assert hm_all.bytes == 8
        assert compress.id in hm_all.consumers
        assert backward_recur.id not in hm_all.consumers
        assert (h0.bytes, h0.consumers) == (4, (expand.id,))
        assert (hm_rebuilt.bytes, hm_rebuilt.consumers) == (8, (backward_recur.id,))


def test_transpose_control_has_reduce_scatter_instead() -> None:
    _, transpose = training("none", transpose=True)
    assert [node.flops for node in transpose.nodes if node.rank == 0] == [1, 0, 1, 1, 1, 0, 1, 1]
    for rank in PARTICIPANTS:
        reductions = [node for node in transpose.nodes if node.rank == rank and node.kind == "reduce_scatter"]
        assert len(reductions) == 1
        reduction = reductions[0]
        assert reduction.phase == "b"
        assert reduction.group == GROUPS[rank]
        assert reduction.bytes == 4
        assert not any(node.phase == "b" and node.kind == "all_gather" for node in transpose.nodes)
