"""The typed analysis families, exercised through the composed operation.

One semantic invariant per family, and per defect: what a family reports for a
real model is the corpus Analyze witness's subject, and whether it runs at all is
every other test's. What is left here is the arithmetic and the failure
semantics -- the work model from both sides, the two capacity verdicts that read
differently, the bound that must not be summed, and the report that must not
disagree with itself.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, special
from tilefoundry import analysis, cli, inspection, target
from tilefoundry.interfaces import access, cost, typeinfer
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import math, sharding, tensor
from tilefoundry_nvidia import cuda

PLACED = Path(__file__).parents[1] / "analysis"
ANALYSIS = Path(__file__).parents[1] / "fixtures" / "analysis"
ACCESS_FOOTPRINT = Path(__file__).parents[1] / "models" / "access_footprint" / "model.py"


class FamilyCase(Case):
    """One program whose family records state the arithmetic a family must keep."""


@case
class InvariantGemmOperands(FamilyCase):
    """The QKV tiles load again even when one operand is invariant in one loop."""

    path: Path = ACCESS_FOOTPRINT
    name: str | None = "TiledQKVProjection"

    def guard(self, state, problems):
        result = analysis.analyze(
            *analysis.check_program(state, state.entry_function()),
            analysis="memory",
        )
        record = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
        gmem = record.traffic.of("gmem")

        assert gmem is not None
        assert gmem.logical == cost.TrafficBytes(read=27_262_976, write=16_777_216)
        assert gmem.total == cost.TrafficBytes(read=18_824_036_352, write=2_214_592_512)


@case
class PartialReshard(FamilyCase):
    """Resolving partials communicates even when all Split axes stay unchanged."""

    path: Path = ANALYSIS / "partial_reshard.py"
    name: str | None = "PartialReshard"

    def guard(self, state, problems):
        by_group_size = {}
        for replicas, shards in ((1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 4)):
            result = analysis.analyze(
                *analysis.check_program(
                    state, state.entry_function(), dims={"replicas": replicas, "shards": shards}
                ),
                analysis="memory",
            )
            completed, unchanged = (
                expr.get_metadata(node, analysis.MemoryMetadata)
                for node in core.collect_exprs(result.function.body)
                if isinstance(node, expr.Call) and isinstance(node.target, sharding.Reshard)
            )
            assert unchanged.communication.of("gpu") is None
            moved = completed.communication.of("gpu")
            if replicas == 1:
                assert moved is None
            else:
                assert moved is not None
                per_gpu = moved.per_unit[completed.topologies.index("gpu")]
                assert per_gpu.read == per_gpu.write > 0
                assert per_gpu == by_group_size.setdefault(replicas, per_gpu)
                assert moved.total == cost.TrafficBytes(
                    read=per_gpu.read * replicas * shards,
                    write=per_gpu.write * replicas * shards,
                )


def test_reshard_across_cards_is_communication() -> None:
    TransposeShard = cli.load_authored_ir(f"{PLACED / 'tp_all_to_all.py'}:TransposeShard")
    result = analysis.analyze(
        *analysis.check_program(TransposeShard, TransposeShard.entry_function()), analysis="memory"
    )
    (reshard,) = (
        node
        for node in core.collect_exprs(result.function.body)
        if isinstance(node, expr.Call) and isinstance(node.target, sharding.Reshard)
    )
    namespace = cli.load_namespace(str(PLACED / "tp_all_to_all.py"))[0]
    held, sent, cards = namespace["HELD_BYTES"], namespace["SENT_BYTES"], namespace["GPUS"]
    assert access.aliased_operand(reshard, target.StorageOwners()) is None
    record = expr.get_metadata(reshard, analysis.MemoryMetadata)
    assert record.buffer_bytes == held
    moved = record.communication.of("gpu").total
    assert (moved.read, moved.write) == (cards * sent, cards * sent)
    assert (
        expr.get_metadata(result.function, analysis.RegionMemoryMetadata).peak_for("gmem").peak_bytes
        == 2 * held
    )


_ALL_FAMILIES = ("compute-cost", "memory", "roofline", "performance")


class _RestatedCapacity(cuda.Target):
    """An H200 whose addressable levels hold what a test needs to say."""

    name = "test.restated_capacity"
    levels: dict[str, int] = {}

    def get_facts(self, facts_type: type, query: object | None = None):
        facts = super().get_facts(facts_type, query)
        if facts_type is not target.MemoryHierarchyFacts:
            return facts
        return replace(
            facts,
            explicit_levels=tuple(
                replace(level, capacity_bytes=self.levels.get(level.name, level.capacity_bytes))
                for level in facts.explicit_levels
            ),
        )


class _TightShared(_RestatedCapacity):
    name = "test.tight_shared"
    levels = {"smem": 105_600}


class _RoomyShared(_RestatedCapacity):
    name = "test.roomy_shared"
    levels = {"smem": 422_400}


class _RoomierShared(_RestatedCapacity):
    name = "test.roomier_shared"
    levels = {"smem": 845_000}


def _calls(function) -> tuple[expr.Call, ...]:
    return tuple(node for node in core.collect_exprs(function.body) if isinstance(node, expr.Call))


@case
class CrossScopePerformance(FamilyCase):
    """The outer stage waits for the inner stage to complete."""

    path: Path = PLACED / "performance_findings.py"
    name: str | None = "_CrossScopePerformance"

    def guard(self, state, problems):
        results = {}
        for name in ("cross_scope", "nested_control"):
            function = next(fn for fn in state.functions if fn.name == name)
            results[name] = analysis.analyze(
                *analysis.check_program(state, function, dims={"seq_len": 8192}),
                analysis=_ALL_FAMILIES,
            )
            assert expr.get_metadata(results[name].function, analysis.PerformanceSummaryMetadata) is not None

        cross_scope = results["cross_scope"]
        timed = []
        context = analysis.build_context(cross_scope.module, cross_scope.function)[-1]
        for call in _calls(cross_scope.function):
            ctx = context.callee_context(call)
            occurrence = expr.get_metadata(call, analysis.PerformanceMetadata)
            if ctx is None or occurrence is None:
                continue
            for primitive in _calls(ctx.function):
                record = expr.get_metadata(primitive, analysis.PerformanceMetadata)
                if record is None:
                    continue
                resolved = replace(
                    record, timeline=analysis.shifted(record.timeline, occurrence.timeline.start_ns)
                )
                for invocation in range(occurrence.timeline.trips):
                    for iteration in range(resolved.timeline.trips):
                        offset = (
                            invocation * occurrence.timeline.stride_ns
                            + iteration * resolved.timeline.stride_ns
                        )
                        timed.append(
                            (
                                primitive,
                                replace(
                                    resolved,
                                    timeline=replace(
                                        resolved.timeline,
                                        start_ns=resolved.timeline.start_ns + offset,
                                        end_ns=resolved.timeline.end_ns + offset,
                                    ),
                                ),
                            )
                        )
        scalar_indices = tuple(
            (call, record)
            for call, record in timed
            if record is not None and isinstance(call.target, math.Binary) and call.type.shape == ()
        )
        stores = tuple(
            (call, record)
            for call, record in timed
            if record is not None and isinstance(call.target, tensor.InsertSlice)
        )
        loads = tuple(
            (call, record)
            for call, record in timed
            if record is not None and isinstance(call.target, sharding.Reshard)
        )

        outer_index = max(scalar_indices, key=lambda item: item[1].timeline.start_ns)[1]
        inner_store = max(
            (
                record
                for _call, record in stores
                if record.timeline.end_ns <= outer_index.timeline.start_ns
            ),
            key=lambda record: record.timeline.end_ns,
        )
        outer_load = min(
            (
                record
                for _call, record in loads
                if record.timeline.start_ns >= outer_index.timeline.end_ns
            ),
            key=lambda record: record.timeline.start_ns,
        )

        assert inner_store.timeline.end_ns == outer_index.timeline.start_ns
        assert outer_index.timeline.end_ns == outer_load.timeline.start_ns


def test_symbolic_stride_adds_address_ops() -> None:
    """Group_index * 32 is an address, not an unbound parameter.

    Address arithmetic executes in each of the 32 position iterations.
    """
    observed = {}
    for name, root in (
        ("literal", "_LiteralStoreOffset"),
        ("symbolic", "_SymbolicStoreOffset"),
    ):
        owner = cli.load_authored_ir(f"{PLACED.parent / 'fixtures/placed/symbolic_offset.py'}:{root}")
        result = analysis.analyze(
            *analysis.check_program(owner, owner.entry_function(), dims={"seq_len": 8192}),
            analysis=_ALL_FAMILIES,
        )
        cost_value = expr.get_metadata(result.function, analysis.ComputeCostMetadata)
        bound = expr.get_metadata(result.function, analysis.RooflineMetadata)
        summary = expr.get_metadata(result.function, analysis.PerformanceSummaryMetadata)
        assert cost_value is not None and bound is not None and summary is not None
        assert bound.memory_ns == 398_459
        integer_ops = cost_value.other_ops.of("integer")
        assert integer_ops is not None
        observed[name] = (
            integer_ops.total,
            integer_ops.per_unit[0],
            bound.ideal_ns,
            summary.timeline.end_ns - summary.timeline.start_ns,
        )

    literal_service, literal_local, literal_roofline, literal_performance = observed["literal"]
    symbolic_service, symbolic_local, symbolic_roofline, symbolic_performance = observed["symbolic"]
    assert literal_roofline == symbolic_roofline == 453_060
    assert symbolic_local - literal_local == 6 * 32
    assert symbolic_service - literal_service == 6 * 32 * 128
    assert symbolic_performance - literal_performance == 6 * 32


@case
class LargeRooflineRounding(FamilyCase):
    path: Path = ANALYSIS / "large_roofline_rounding.py"
    name: str | None = "_LargeRooflineRounding"

    def guard(self, state, problems):
        result = analysis.analyze(
            *analysis.check_program(state, state.entry_function()),
            analysis="roofline",
        )
        bound = expr.get_metadata(result.function, analysis.RooflineMetadata)

        assert bound is not None
        assert bound.compute_ns == 197_014_925_373_451
        assert bound.ideal_ns == 197_014_925_373_451


_SPLIT_GRID = 128


def test_matmul_work_ignores_split_axis() -> None:
    """One gemm, two layouts of the weight, one per-unit answer.

    Split the result's last axis and the axis sharding adds lands where a batch
    is read from, so counting ``batch * m * n`` charges the rows twice and never
    divides by the grid. Counting the result's elements does not care where the
    axis went, and the two spellings agree on the work and the predicted time.
    """
    _SplitLastAxis = cli.load_authored_ir(f"{ANALYSIS / 'split_gemm_last_axis.py'}:_SplitLastAxis")
    _SplitStripMajor = cli.load_authored_ir(
        f"{ANALYSIS / 'split_gemm_strip_major.py'}:_SplitStripMajor"
    )
    per_layout = {}
    for owner, name in ((_SplitLastAxis, "last_axis"), (_SplitStripMajor, "strip_major")):
        function = next(item for item in owner.functions if item.name == name)
        report = analysis.analyze(*analysis.check_program(owner, function), analysis="performance")
        product = next(
            node
            for node in core.collect_exprs(report.function.body)
            if isinstance(node, expr.Call) and type(node.target).__name__ == "MatMul"
        )
        cost_value = expr.get_metadata(product, analysis.ComputeCostMetadata)
        summary = expr.get_metadata(report.function, analysis.PerformanceSummaryMetadata)
        bf16 = cost_value.flops.of("bf16")
        assert bf16 is not None
        per_layout[name] = (
            bf16.total,
            bf16.per_unit[0],
            summary.timeline.end_ns,
        )

    for name, (whole, unit, _predicted) in per_layout.items():
        assert whole == unit * _SPLIT_GRID, f"{name} did not divide by the grid"
    assert per_layout["last_axis"] == per_layout["strip_major"]


@pytest.mark.parametrize(
    "name", ["_RuntimeMatMul", "_RuntimeConv", "_RuntimeRMSNorm", "_RuntimeSoftMax", "_RuntimeLayerNorm"]
)
def test_work_over_a_runtime_reduction_is_refused_by_its_count(name, capfd) -> None:
    """A reduction over ``x[:, 0:n]`` checks, and its work is refused where it is counted.

    The work multiplies by the reduced extent ``n``; what refuses it is the element count of an
    operand holding ``n``, which has no number to give. Every relation on the way is one isl reads.
    """
    owner = cli.load_authored_ir(f"{ANALYSIS / 'runtime_slice_size.py'}:{name}")
    checked = analysis.check_program(owner, owner.entry_function())
    with pytest.raises(analysis.Error, match="numel: tensor extent"):
        analysis.analyze(*checked, analysis="compute-cost")
    assert "syntax error" not in capfd.readouterr().err


@pytest.mark.parametrize("name", ["_RuntimeRMSNorm", "_RuntimeSoftMax", "_RuntimeLayerNorm"])
def test_a_runtime_row_is_bounded_by_the_extent_it_holds(name) -> None:
    """A row of ``x[:, 0:n]`` normalised whole is bounded by the operand's own extent ``n``.

    The row is free in every image, so its bound is a parameter of each relation, bound to the
    extent object the operand holds rather than spelled into the relation's text.
    """
    owner = cli.load_authored_ir(f"{ANALYSIS / 'runtime_slice_size.py'}:{name}")
    _, function = analysis.check_program(owner, owner.entry_function())
    call = next(
        node
        for node in core.collect_exprs(function.body)
        if isinstance(node, expr.Call) and type(node.target).__name__ in ("RMSNorm", "SoftMax", "LayerNorm")
    )
    ctx = typeinfer.TypeInferContext()
    typeinfer.inference_type(call, ctx)
    extent = ctx.type_of(call.args[0]).shape[1]
    walked = [value for relation in access.relations_of(call, ctx) for value in relation.values.values()]
    assert walked and all(value is extent for value in walked)


def test_capacity_overflow_reports_error() -> None:
    """A placement error is report data rather than an aborted analysis.

    One shared tile of this program is twice what the tight machine states for
    that level. The solver still places it and its pointwise add result in one
    buffer, then reports that solved high-water against capacity. Restating
    capacity changes only the error, not the logical lifetimes or placement.
    """
    _SharedTile = cli.load_authored_ir(f"{ANALYSIS / 'shared_tile.py'}:_SharedTile")
    tight = replace(_SharedTile, target=_TightShared("nvidia.h200_sxm"))
    split = next(function for function in tight.functions if function.name == "split")
    roomy = replace(_SharedTile, target=_RoomyShared("nvidia.h200_sxm"))

    tight_memory = analysis.analyze(*analysis.check_program(tight, split), analysis="memory")
    tight_record = expr.get_metadata(tight_memory.function, analysis.RegionMemoryMetadata)
    assert tight_record.errors == ("smem peak 206.25KiB exceeds capacity 103.12KiB",)
    assert '#   error="smem peak 206.25KiB exceeds capacity 103.12KiB"' in inspection.render_text(
        inspection.render_analysis(tight_memory)
    )
    assert inspection.render_analysis(tight_memory).data["functions"][0]["function_records"]["memory"][
        "errors"
    ] == ["smem peak 206.25KiB exceeds capacity 103.12KiB"]

    tight_performance = analysis.analyze(*analysis.check_program(tight, split), analysis="performance")
    assert (
        expr.get_metadata(tight_performance.function, analysis.RegionMemoryMetadata).errors == tight_record.errors
    )

    unrestated = next(item for item in _SharedTile.functions if item.name == "split")
    held = expr.get_metadata(
        analysis.analyze(
            *analysis.check_program(_SharedTile, unrestated),
            analysis="memory",
            options=analysis.MemoryOptions(timeout_seconds=1.0),
        ).function,
        analysis.RegionMemoryMetadata,
    ).peaks
    assert next(item.peak_bytes for item in held if item.memory_level == "smem") == 211_200

    fits = analysis.analyze(
        *analysis.check_program(roomy, next((item for item in roomy.functions if item.name == "split"))),
        analysis="performance",
    )
    summary = expr.get_metadata(fits.function, analysis.PerformanceSummaryMetadata)
    assert summary is not None
    fits_memory = expr.get_metadata(fits.function, analysis.RegionMemoryMetadata)
    assert fits_memory.solver_status == "feasible"
    assert fits_memory.errors == ()
    assert summary.timeline.end_ns > 0

    wider = replace(_SharedTile, target=_RoomierShared("nvidia.h200_sxm"))
    relieved = analysis.analyze(
        *analysis.check_program(wider, next((item for item in wider.functions if item.name == "split"))),
        analysis="memory",
    )
    assert [
        (type(item.value.expr), item.value.index, item.memory_level, item.bytes, item.defined_at, item.last_used_at)
        for item in expr.get_metadata(fits.function, analysis.RegionMemoryMetadata).lifetimes
    ] == [
        (type(item.value.expr), item.value.index, item.memory_level, item.bytes, item.defined_at, item.last_used_at)
        for item in expr.get_metadata(relieved.function, analysis.RegionMemoryMetadata).lifetimes
    ]


def test_performance_runs_without_the_target_parallel_level() -> None:
    """A program that declares only cards counts its waves over the cards."""
    _GpuOnlyGemm = cli.load_authored_ir(f"{ANALYSIS / 'gpu_only_gemm.py'}:_GpuOnlyGemm")
    predicted = []
    for chosen in ({}, {"topology": "gpu"}):
        result = analysis.analyze(
            *analysis.check_program(_GpuOnlyGemm, _GpuOnlyGemm.functions[0], **chosen),
            analysis="performance",
            **chosen,
        )
        summary = expr.get_metadata(result.function, analysis.PerformanceSummaryMetadata)
        predicted.append((result.topology, summary.timeline))

    assert predicted[0] == predicted[1]


def test_local_duration_prices_stated_rates() -> None:
    """Compute holes fail while unstated memory levels remain unpriced.

    A compute kind promises work the machine must price, so a missing rate is an
    error. Memory traffic is timed only at levels with a stated bandwidth; the
    independently overlappable levels set a maximum rather than a sum.
    """
    _PricingBoundary = cli.load_authored_ir(f"{ANALYSIS / 'pricing_boundary.py'}:_PricingBoundary")
    tgt = _PricingBoundary.resolve_target()
    throughput = tgt.get_facts(target.ThroughputFacts)
    services = tgt.get_facts(target.PerformanceServiceFacts)
    result = analysis.analyze(
        *analysis.check_program(_PricingBoundary, _PricingBoundary.functions[0]),
        analysis=("compute-cost", "memory"),
    )
    records = [expr.get_metadata(call, analysis.ComputeCostMetadata) for call in _calls(result.function)]
    work = next(
        record
        for record in records
        if record is not None and any(spread.per_unit[0] for _name, spread in record.flops.kinds)
    )

    with pytest.raises(
        analysis.Error,
        match=r"^performance: selected topology 'thread', but the target's "
        r"one-unit throughputs are stated for 'cta'$",
    ):
        analysis.local_duration_ns(work, throughput, services, topology="thread")

    with pytest.raises(analysis.Error, match=r"unknown compute dtype 'f9e9m9'"):
        analysis.local_duration_ns(
            replace(
                work,
                flops=analysis.Breakdown(
                    (
                        *work.flops.kinds,
                        ("f9e9m9", analysis.Spread(total=8, per_unit=(8,), logical_groups=(((), 8),))),
                    )
                ),
            ),
            throughput,
            services,
            topology="cta",
        )

    crossed = analysis.MemoryMetadata(
        topologies=("cta",),
        traffic=analysis.Breakdown(
            (
                (
                    throughput.bandwidth_level,
                    analysis.Spread(
                        total=cost.TrafficBytes(read=4096),
                        per_unit=(cost.TrafficBytes(read=4096),),
                        logical_groups=(((), cost.TrafficBytes(read=4096)),),
                    ),
                ),
                (
                    "smem",
                    analysis.Spread(
                        total=cost.TrafficBytes(read=8192),
                        per_unit=(cost.TrafficBytes(read=8192),),
                        logical_groups=(((), cost.TrafficBytes(read=8192)),),
                    ),
                ),
            )
        ),
    )
    assert (
        analysis.local_duration_ns(
            analysis.ComputeCostMetadata(),
            throughput,
            replace(services, unit_bandwidth=()),
            moved=crossed,
            topology="cta",
        )
        == 0
    )
    priced = replace(
        services,
        unit_bandwidth=((throughput.bandwidth_level, 1024_000_000_000), ("smem", 1024_000_000_000)),
    )
    assert (
        analysis.local_duration_ns(analysis.ComputeCostMetadata(), throughput, priced, moved=crossed, topology="cta")
        == 8
    )


CASES = special(FamilyCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_family_case(case: FamilyCase) -> None:
    check_case(case)
