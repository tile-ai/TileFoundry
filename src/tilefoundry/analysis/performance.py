"""Place modeled work by querying the shared IterationScope tree."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from tilefoundry import target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr

from .compute_cost import inflight_bytes, local_duration_ns
from .errors import Error
from .iteration_scope import IterationScope
from .metadata import (
    ComputeCostMetadata,
    MemoryMetadata,
    PerformanceMetadata,
    PerformanceSummaryMetadata,
    RooflineMetadata,
    TimelineMetadata,
)
from .visitor import AnalyzeContext

SELECTOR = "performance"


@dataclass
class PerformanceContext(AnalyzeContext):
    """State carried through the performance-family expression walk."""

    facts: target.ThroughputFacts | None = None
    active: int = 1
    parallel: target.TopologyLimits | None = None
    occurrences: list[tuple[IterationScope, expr.Call, int]] = field(default_factory=list)


class PerformanceVisitor(valuation.Visitor[None]):
    """Collect one duration per Call in authored order."""

    def visit_Call(self, call, ctx):
        self.visit_operands(call, ctx)
        callee = ctx.callee
        if callee is None:
            return self.default_visit_leaf(call, (), ctx)
        summary = expr.get_metadata(callee, PerformanceSummaryMetadata, ctx=ctx)
        if summary is None:
            raise Error(f"performance: missing summary for {callee.name!r}")
        waves = wave_count(ctx.definitions[id(callee)], ctx.parallel)
        duration = (summary.timeline.end_ns - summary.timeline.start_ns) // waves
        ctx.occurrences.append((ctx.scope, call, duration))

    def default_visit_leaf(
        self, node: expr.Expr, operands: tuple[None, ...], ctx: PerformanceContext
    ) -> None:
        if not isinstance(node, expr.Call):
            return
        scope = ctx.scope
        cost = expr.get_metadata(node, ComputeCostMetadata)
        moved = expr.get_metadata(node, MemoryMetadata)
        if cost is None or moved is None:
            raise Error(f"performance: missing compute/memory record for {node!r}")
        if ctx.facts is None:
            raise Error("performance: visitor context is missing target facts")
        inflight = inflight_bytes(node, scope, ctx.target, ctx.facts.bandwidth_level)
        duration = local_duration_ns(
            cost,
            ctx.facts,
            ctx.target.get_facts(target.PerformanceServiceFacts, (ctx.topology, ctx.active, inflight)),
            moved=moved,
            topology=ctx.topology,
            units=min(scope.mesh_units(ctx.topology), ctx.active),
        )
        ctx.occurrences.append((scope, node, duration))


def wave_count(scope, topology) -> int:
    """Whole waves of *topology*'s physical units the units *scope* runs need."""
    return -(-scope.active_units(topology.name) // topology.max_physical_units)


def schedule(occurrences: list[tuple[IterationScope, expr.Call, int]]) -> int:
    """Charge each complete loop to its parent while timing its first iteration.

    A single stride can cover outer iterations only when their bodies contain
    no other work between successive runs of the inner loop.
    """
    starts = {}
    periods: dict[IterationScope, int] = defaultdict(int)
    records = []
    elapsed = 0
    for scope, call, duration in occurrences:
        if not duration:
            continue
        loops = scope.loop_scopes
        start = elapsed
        for loop in loops:
            start = starts.setdefault(loop, start) + periods[loop]
        records.append((call, start, duration, loops))

        span = duration
        for loop in reversed(loops):
            periods[loop] += span
            span *= loop.trips()
        elapsed += span

    for call, start, duration, loops in records:
        trips, stride = 1, 0
        for loop in reversed(loops):
            count = loop.trips()
            if count == 1:
                continue
            if trips == 1:
                stride = periods[loop]
            elif periods[loop] != trips * stride:
                break
            trips *= count
        timeline = TimelineMetadata(
            start_ns=start, end_ns=start + duration, trips=trips, stride_ns=stride
        )
        call.attach_metadata(PerformanceMetadata(timeline))
    return elapsed


def analyze_performance(function: core.Function, context: AnalyzeContext) -> None:
    """Attach flat occurrence intervals and one function envelope.

    Rates are those of the units the function's meshes run, and the envelope
    repeats once per wave of those units.
    """
    if context.topology is None:
        raise Error("performance requires a resolved topology")
    topologies = context.target.get_facts(target.TopologyFacts)
    selected = topologies.topology(context.topology)
    topology = topologies.parallel()
    if (
        topology is None
        or topology.max_physical_units is None
        or all(level.name != topology.name for level in context.topologies)
    ):
        topology = selected
    units = context.scope.active_units(context.topology)
    physical = selected.max_physical_units
    active = min(units, physical)
    performance_context = PerformanceContext(
        **vars(context),
        facts=context.target.get_facts(target.ThroughputFacts),
        active=active,
        parallel=topology,
    )
    PerformanceVisitor().visit(function.body, performance_context)
    summary_end = schedule(performance_context.occurrences)
    roofline = expr.get_metadata(function, RooflineMetadata)
    if function is context.entry and roofline is not None:
        summary_end = max(summary_end, roofline.ideal_ns)
    function.attach_metadata(PerformanceSummaryMetadata(
            timeline=TimelineMetadata(
                start_ns=0, end_ns=summary_end * wave_count(context.scope, topology)
            ),
            wave=(units, physical),
        ))


__all__ = ["SELECTOR", "analyze_performance"]
