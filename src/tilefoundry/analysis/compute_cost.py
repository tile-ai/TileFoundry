"""Count typed floating-point and other operations in authored HIR."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from tilefoundry import target
from tilefoundry.interfaces import cost, valuation
from tilefoundry.ir import core, expr, types, utils

from .errors import Error
from .iteration_scope import Repeats, ScopeBuilder, units_at
from .liveness import result_copies
from .metadata import ComputeCostMetadata, ExecutionMeshMetadata, MemoryMetadata
from .precision import Precision
from .quantity import Breakdown, added, breakdown, scaled, shares
from .visitor import AnalyzeContext

SELECTOR = "compute-cost"


def counts(values: dict) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((getattr(kind, "name", kind), value) for kind, value in values.items()))


def level_value(held: Breakdown[int], topologies: tuple[str, ...], topology: str | None):
    return tuple(shares(held, topologies, topology).items())


def is_structural_occurrence(
    cost_value: ComputeCostMetadata,
    moved: MemoryMetadata | None = None,
    *,
    topology: str,
) -> bool:
    """Whether an occurrence asks for nothing this model puts on a clock."""
    return (
        all(not value for _, value in level_value(cost_value.flops, cost_value.topologies, topology))
        and all(
            not value for _, value in level_value(cost_value.other_ops, cost_value.topologies, topology)
        )
        and not any(
            traffic.total_bytes
            for traffic in (
                shares(moved.traffic.storage, moved.topologies, topology).values()
                if moved is not None
                else ()
            )
        )
    )


def local_duration_ns(
    cost_value: ComputeCostMetadata,
    facts: target.ThroughputFacts,
    services: target.PerformanceServiceFacts,
    *,
    moved: MemoryMetadata | None = None,
    topology: str | None = None,
    scale: int = 1,
    units: int = 1,
) -> int:
    """Price one occurrence's projected work against one unit's throughputs.

    At the bandwidth level, one unit moves its share of the occurrence's
    footprint: one window's bytes over the *units* that window holds.
    """
    if topology is None:
        raise Error("performance: no topology was selected")
    if services.topology != topology:
        raise Error(
            f"performance: selected topology {topology!r}, but the "
            f"target's one-unit throughputs are stated for {services.topology!r}"
        )
    if is_structural_occurrence(cost_value, moved, topology=topology):
        return 0

    compute_ns = 0
    for name, value in level_value(cost_value.flops, cost_value.topologies, topology):
        if not value:
            continue
        dtype = getattr(expr.DType, name, None)
        if dtype is None:
            raise Error(f"performance: unknown compute dtype {name!r}")
        throughput = services.flops(dtype)
        if throughput is None or throughput <= 0:
            raise Error(
                f"performance: target states no one-unit throughput for dtype "
                f"{name!r} at {topology!r}"
            )
        compute_ns += -(-(value * scale * 1_000_000_000) // throughput)

    for kind, value in level_value(cost_value.other_ops, cost_value.topologies, topology):
        if not value:
            continue
        throughput = services.ops(kind)
        if throughput is None or throughput <= 0:
            raise Error(
                f"performance: target states no one-unit throughput for {kind!r} "
                f"work at {topology!r}"
            )
        compute_ns += -(-(value * scale * 1_000_000_000) // throughput)

    memory_ns = 0
    storage_traffic = (
        shares(moved.traffic.storage, moved.topologies, topology) if moved is not None else {}
    )
    unique = None if moved is None or moved.footprint is None else moved.footprint.bytes_at(facts.bandwidth_level)
    for memory_level, traffic in storage_traffic.items():
        crossed = traffic.total_bytes * scale
        if unique is not None and memory_level == facts.bandwidth_level:
            crossed = -(-unique[0] // units) * scale
        throughput = services.bandwidth(memory_level)
        if not crossed or throughput is None:
            continue
        if throughput <= 0:
            raise Error(
                f"performance: target states no one-unit throughput for level "
                f"{memory_level!r} at {topology!r}"
            )
        duration = -(-(crossed * 1_000_000_000) // throughput)
        memory_ns = max(memory_ns, duration)

    sent = (
        traffic_bytes(
            moved.traffic.communication,
            moved.topologies,
            topology,
            topology,
        )
        * scale
        if moved is not None
        else 0
    )
    link_ns = 0
    if sent:
        rate = services.bandwidth(topology)
        if rate:
            link_ns = -(-(sent * 1_000_000_000) // rate)
    return max(compute_ns, memory_ns, link_ns)


def inflight_bytes(call: expr.Call, scope, tgt, level: str) -> int | None:
    """Bytes one parallel unit keeps in flight for *call*'s traffic at *level*.

    An asynchronous copy (TMA, ``cp.async``) keeps every stage of its buffer in
    flight: one unit's bytes at *level* times the slots its buffer declares. A
    synchronous access keeps one 16-byte access per thread of the unit, and as
    many threads as the finest topology allows when the program states none.
    """
    facts = tgt.get_facts(target.TopologyFacts)
    parallel_topology = facts.parallel()
    if parallel_topology is None or not facts.topologies:
        return None
    op = getattr(call.target, "op", call.target)
    if getattr(expr.schema_of(type(op)), "category", None) == "async":
        moved = expr.get_metadata(call, MemoryMetadata)
        stage = None if moved is None else shares(moved.traffic.storage, moved.topologies, parallel_topology.name).get(level)
        slots = max((result_copies(scope.capture_root(arg)) for arg in call.args), default=1)
        return None if stage is None else stage.total_bytes * slots
    finest = facts.topologies[-1]
    threads = finest.max_logical_units
    if scope.mesh is not None and finest.name in utils.topology_names(scope.mesh):
        threads = min(threads, scope.mesh_units(finest.name) // scope.mesh_units(parallel_topology.name))
    return None if threads is None else threads * 16


def call_cost_record(
    node: expr.Call,
    locals_by_unit: dict[str, cost.Context],
    units: int,
    whole: cost.Context,
    asked: str | None = None,
) -> ComputeCostMetadata:
    """Measure one Call in logical, expanded, and every topology-unit domain."""
    flops_by_unit: list[tuple[tuple[str, int], ...]] = []
    other_ops_by_unit: list[tuple[tuple[str, int], ...]] = []
    total_flops: tuple[tuple[str, int], ...] = ()
    total_other_ops: tuple[tuple[str, int], ...] = ()
    try:
        logical = cost.Visitor().visit(node, whole)
    except (ValueError, expr.VerifyError) as error:
        raise Error(str(error)) from None
    for topology, local in locals_by_unit.items():
        try:
            cost_value = cost.Visitor().visit(node, local)
        except (ValueError, expr.VerifyError) as error:
            raise Error(str(error)) from None
        unit_flops = counts(cost_value.flops)
        unit_other_ops = counts(cost_value.service)
        flops_by_unit.append(unit_flops)
        other_ops_by_unit.append(unit_other_ops)
        if topology == (asked or next(iter(locals_by_unit))):
            total_flops = tuple((name, value * units) for name, value in unit_flops)
            total_other_ops = tuple((kind, value * units) for kind, value in unit_other_ops)
    return ComputeCostMetadata(
        topologies=tuple(locals_by_unit),
        flops=breakdown(
            dict(total_flops),
            tuple(dict(values) for values in flops_by_unit),
            0,
            logical=dict(counts(logical.flops)),
        ),
        other_ops=breakdown(
            dict(total_other_ops),
            tuple(dict(values) for values in other_ops_by_unit),
            0,
            logical=dict(counts(logical.service)),
        ),
    )


def traffic_bytes(
    held: Breakdown[cost.TrafficBytes],
    topologies: tuple[str, ...],
    kind: str,
    topology: str | None,
) -> int:
    moved = shares(held, topologies, topology).get(kind)
    return moved.total_bytes if moved is not None else 0


def add_counts(tgt: dict[str, int], values, trips: int) -> None:
    for name, value in values:
        tgt[name] = tgt.get(name, 0) + value * trips


def domain_values(held: Breakdown[int], domain: str) -> tuple[tuple[str, int], ...]:
    return tuple((name, getattr(spread, domain)) for name, spread in held.kinds)


def accumulate_logical(into, name, spread, ctx):
    """Consume local loop dependencies, retaining only this definition's formals."""
    precision = Precision.EXACT
    callee = ctx.callee if ctx.call_site is not None else None
    scope = (
        ctx.callee_scope
        if ctx.call_site is not None
        and ctx.callee_context() is not None
        and not (isinstance(callee, core.Function) and callee.is_boundary)
        else ctx.scope
    )
    for dependencies, value in spread.logical_groups:
        changing = set().union(
            *(scope.provenance.varies(dependency) for dependency in dependencies)
        )
        factor, bounded = scope.dependency_trips(dependencies)
        precision = precision.join(bounded)
        formals = tuple(formal for formal in ctx.scope.root.owner.params if id(formal) in changing)
        key = (name, tuple(id(formal) for formal in formals))
        value = scaled(value, factor)
        if key in into:
            value = added(into[key][1], value)
        into[key] = formals, value
    return precision


def with_dependencies(held, dependencies):
    """State a primitive's logical groups using its operand dependencies."""
    return replace(
        held,
        kinds=tuple(
            (name, replace(spread, logical_groups=((dependencies, spread.logical),)))
            for name, spread in held.kinds
        ),
    )


def grouped_breakdown(held, groups):
    """Publish a definition's logical groups beside its local numeric view."""
    return replace(
        held,
        kinds=tuple(
            (
                name,
                replace(
                    spread,
                    logical_groups=tuple(
                        (dependencies, value)
                        for (kind, _), (dependencies, value) in groups.items()
                        if kind == name
                    ),
                ),
            )
            for name, spread in held.kinds
        ),
    )


def accumulate(
    ctx: "ComputeCostContext",
    record: ComputeCostMetadata,
    repeats: Repeats,
) -> None:
    for held, groups in (
        (record.flops, ctx.flop_groups),
        (record.other_ops, ctx.other_groups),
    ):
        for name, spread in held.kinds:
            bounded = accumulate_logical(groups, name, spread, ctx)
            ctx.widen(bounded)
    add_counts(ctx.flops, domain_values(record.flops, "total"), repeats.loop_trips)
    add_counts(ctx.other_ops, domain_values(record.other_ops, "total"), repeats.loop_trips)
    for index, topology in enumerate(record.topologies):
        held = ctx.by_unit.setdefault(topology, {"flops": {}, "other_ops": {}})
        add_counts(
            held["flops"],
            ((name, spread.at(index)) for name, spread in record.flops.kinds),
            repeats.loop_trips,
        )
        add_counts(
            held["other_ops"],
            ((name, spread.at(index)) for name, spread in record.other_ops.kinds),
            repeats.loop_trips,
        )


@dataclass
class ComputeCostContext(AnalyzeContext):
    flop_groups: dict = field(default_factory=dict)
    other_groups: dict = field(default_factory=dict)
    topology_names: tuple[str, ...] = ()
    flops: dict[str, int] = field(default_factory=dict)
    other_ops: dict[str, int] = field(default_factory=dict)
    by_unit: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    precision: list[Precision] = field(default_factory=lambda: [Precision.EXACT])

    def widen(self, precision: Precision) -> None:
        """Fold *precision* into the one every counted quantity so far has."""
        self.precision[0] = self.precision[0].join(precision)


class ComputeCostVisitor(valuation.Visitor[None]):
    """Attach per-Call work and accumulate multiplicity-aware totals."""

    def default_visit_leaf(
        self, node: expr.Expr, operands: tuple[None, ...], ctx: ComputeCostContext
    ) -> None:
        if not isinstance(node, expr.Call):
            return
        if not ctx.topology_names:
            raise Error("compute-cost: visitor context is missing its cost context")
        repeats = ctx.scope.repeats_of(node, ctx.topology)
        callee = ctx.callee
        if callee is None:
            record = call_cost_record(
                node,
                {topology: replace(ctx, topology=topology) for topology in ctx.topology_names},
                repeats.mesh_units,
                replace(ctx, topology=None),
                ctx.topology,
            )
            dependencies = ctx.scope.provenance.dependencies(node)

            record = replace(
                record,
                flops=with_dependencies(record.flops, dependencies),
                other_ops=with_dependencies(record.other_ops, dependencies),
            )
        else:
            record = expr.get_metadata(callee, ComputeCostMetadata, ctx=ctx)
            if isinstance(callee, core.Function) and callee.is_boundary:
                dependencies = ctx.scope.provenance.dependencies(node)
                record = replace(
                    record,
                    flops=with_dependencies(record.flops, dependencies),
                    other_ops=with_dependencies(record.other_ops, dependencies),
                )
        node.attach_metadata(record)
        ctx.widen(repeats.trips_precision)
        ctx.widen(record.precision)
        accumulate(ctx, record, repeats)


def boundary_mesh(function: core.Function, context: AnalyzeContext) -> types.Mesh | None:
    """Resolve the active execution mesh for a pass boundary Function."""
    inferred = None if context.scope is None else context.scope.mesh
    if inferred is not None:
        return inferred
    for item in (*(param.type for param in function.params), function.return_type):
        for leaf in utils.leaves_of(item):
            shard = types.shard_layout_of(getattr(leaf, "layout", None))
            if shard is not None:
                return shard.mesh
    return None


def boundary_topology_factors(
    function: core.Function,
    mesh: types.Mesh | None,
    topology: str,
    context: AnalyzeContext,
) -> tuple[int, int]:
    """Return ``(partition_units, replicated_units)`` for *function* on *topology*."""
    total_units = (
        units_at(mesh, topology, context.topologies)
        if mesh is not None and topology in utils.topology_names(mesh)
        else (context.scope.mesh_units(topology) if context.scope is not None else 1)
    )
    leaves = [
        leaf
        for item in (*(param.type for param in function.params), function.return_type)
        for leaf in utils.leaves_of(item)
        if isinstance(leaf, types.TensorType)
    ]
    ref_mesh = None
    for leaf in leaves:
        shard = types.shard_layout_of(leaf.layout)
        if shard is not None and topology in utils.topology_names(shard.mesh):
            candidate = utils.topology_mesh(shard.mesh, topology)
            if ref_mesh is None or len(candidate.shape) > len(ref_mesh.shape):
                ref_mesh = candidate
    if ref_mesh is None:
        return max(1, total_units), 1
    partition_units = 1
    for ordinal, extent in enumerate(ref_mesh.shape):
        if extent <= 1:
            continue
        if any(
            isinstance(
                utils.attrs_by_axis(leaf, ref_mesh)[topology, ordinal],
                (types.Split, types.Varying),
            )
            for leaf in leaves
        ):
            partition_units *= extent
    replicated_units = max(1, total_units // max(1, partition_units))
    return max(1, partition_units), replicated_units


def analyze_declared_flops_cost(
    function: core.Function,
    cost_context: ComputeCostContext,
) -> ComputeCostMetadata:
    """Build exact ComputeCostMetadata from ``@func(flops=...)`` on a pass boundary."""
    mesh = boundary_mesh(function, cost_context)
    units = tuple(cost_context.topology_names)
    asked = cost_context.topology or (units[0] if units else None)
    logical_flops: dict[str, int] = {}
    total_flops: dict[str, int] = {}
    per_unit_flops: list[dict[str, int]] = [{} for _ in units]
    formals = tuple(
        param
        for param in function.params
        if isinstance(param.type, (types.TensorType, types.TupleType))
    )
    factors_by_topo = {
        topo: boundary_topology_factors(function, mesh, topo, cost_context)
        for topo in units
    }
    asked_replicated = factors_by_topo[asked][1] if asked in factors_by_topo else 1
    groups: dict = {}
    for dtype_name, raw_count in function.flops:
        resolved = expr.static_dim_value(raw_count)
        if resolved is None:
            raise Error(
                f"compute-cost: boundary function {function.name!r} has unresolved symbolic flops "
                f"for {dtype_name!r}: {raw_count!r}"
            )
        if not resolved:
            continue
        logical_flops[dtype_name] = resolved
        total_flops[dtype_name] = resolved * asked_replicated
        for idx, topo in enumerate(units):
            part_units, _ = factors_by_topo[topo]
            per_unit_flops[idx][dtype_name] = -(-resolved // part_units)
        groups[(dtype_name, tuple(id(p) for p in formals))] = (formals, resolved)

    flops_breakdown = grouped_breakdown(
        breakdown(total_flops, tuple(per_unit_flops), 0, logical=logical_flops),
        groups,
    )
    other_breakdown = breakdown({}, tuple({} for _ in units), 0)
    return ComputeCostMetadata(
        topologies=units,
        precision=Precision.EXACT,
        flops=flops_breakdown,
        other_ops=other_breakdown,
    )


def remap_formal_dependencies(held: Breakdown[int], param_map: dict[int, expr.Var]) -> Breakdown[int]:
    """Rewrite logical-group parameter dependencies from a cloned reference to its boundary."""
    return replace(
        held,
        kinds=tuple(
            (
                name,
                replace(
                    spread,
                    logical_groups=tuple(
                        (tuple(param_map.get(id(dep), dep) for dep in deps), val)
                        for deps, val in spread.logical_groups
                    ),
                ),
            )
            for name, spread in held.kinds
        ),
    )


def analyze_reference_compute_cost(
    function: core.Function,
    context: AnalyzeContext,
) -> ComputeCostMetadata:
    """Derive ComputeCostMetadata for a pass boundary from its ``@reference`` decomposition."""
    ref_fn = function.reference_fn
    assert ref_fn is not None
    cloner = valuation.InstantiateDimensionCloner(None)
    temp_mod = replace(context.module, functions=(*context.module.functions, ref_fn))
    reached_ctxs = tuple(
        valuation.definitions(valuation.Context(temp_mod, ref_fn), postorder=True)
    )
    mesh_by_orig_id = {}
    for rc in reached_ctxs:
        cloner.function(rc.function)
        mesh_meta = expr.get_metadata(rc.function, ExecutionMeshMetadata)
        if mesh_meta is not None:
            mesh_by_orig_id[id(rc.function)] = mesh_meta
    cloned_mod = cloner.module(temp_mod)
    cloned_ref = cloner.function(ref_fn)
    for orig_id, mesh_meta in mesh_by_orig_id.items():
        cloner.functions[orig_id].attach_metadata(mesh_meta)
    if expr.get_metadata(cloned_ref, ExecutionMeshMetadata) is None:
        parent_mesh = expr.get_metadata(function, ExecutionMeshMetadata)
        if parent_mesh is not None:
            cloned_ref.attach_metadata(parent_mesh)

    definitions = {}
    for rc in tuple(
        valuation.definitions(valuation.Context(cloned_mod, cloned_ref), postorder=True)
    ):
        local = AnalyzeContext(
            module=rc.module,
            function=rc.function,
            target=rc.target,
            topologies=rc.topologies,
            owner=rc.function,
            topology=context.topology,
            options=context.options,
            entry=cloned_ref,
            definitions=definitions,
        )
        ScopeBuilder(
            rc.module,
            rc.function,
            ctx=local,
            is_root=rc.function is cloned_ref,
        ).build()
        definitions[id(rc.function)] = local.scope
        analyze_compute_cost(rc.function, local)

    record = expr.get_metadata(cloned_ref, ComputeCostMetadata)
    assert record is not None
    param_map = {id(rp): fp for rp, fp in zip(cloned_ref.params, function.params)}
    return replace(
        record,
        flops=remap_formal_dependencies(record.flops, param_map),
        other_ops=remap_formal_dependencies(record.other_ops, param_map),
    )


def analyze_compute_cost(function: core.Function, context: AnalyzeContext) -> None:
    """Attach one-trip work per Call and multiplicity-aware totals per Function."""
    topology = context.topology
    topologies = context.topologies
    topology_names = tuple(each.name for each in topologies) or (topology,)
    cost_context = ComputeCostContext(
        **vars(context),
        topology_names=tuple(dict.fromkeys(name for name in topology_names if name is not None)),
    )
    for name in cost_context.topology_names:
        cost_context.by_unit.setdefault(name, {"flops": {}, "other_ops": {}})
    if function.is_boundary:
        if function.reference_fn is not None:
            function.attach_metadata(analyze_reference_compute_cost(function, context))
            return
        if function.flops:
            function.attach_metadata(analyze_declared_flops_cost(function, cost_context))
            return
        cost_context.widen(Precision.LOWER_BOUND)
        function.attach_metadata(summary(cost_context))
        return
    if function.body is not None:
        ComputeCostVisitor().visit(function.body, cost_context)
    function.attach_metadata(summary(cost_context))


def summary(ctx):
    units = tuple(ctx.by_unit)
    return ComputeCostMetadata(
        topologies=units,
        precision=ctx.precision[0],
        flops=grouped_breakdown(
            breakdown(
                ctx.flops,
                tuple(ctx.by_unit[u]["flops"] for u in units),
                0,
            ),
            ctx.flop_groups,
        ),
        other_ops=grouped_breakdown(
            breakdown(
                ctx.other_ops,
                tuple(ctx.by_unit[u]["other_ops"] for u in units),
                0,
            ),
            ctx.other_groups,
        ),
    )


__all__ = [
    "SELECTOR",
    "accumulate_logical",
    "analyze_compute_cost",
    "grouped_breakdown",
    "inflight_bytes",
    "local_duration_ns",
    "with_dependencies",
]
