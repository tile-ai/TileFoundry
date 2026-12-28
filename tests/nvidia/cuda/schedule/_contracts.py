"""Contracts shared by explicitly opted-in CUDA scheduled programs."""

from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.nvidia.cuda.schedule._support import (
    _assert_live_smem_views_do_not_overlap,
    _direct_operand_matches,
    _region_key,
    _RetainedStatements,
)
from tilefoundry import analysis, cli, inspection, target
from tilefoundry.interfaces import access, valuation
from tilefoundry.ir import core, dim, expr, hir, tir, types
from tilefoundry.ir.expr import op_registry
from tilefoundry.ir.hir import math as math_ir
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory
from tilefoundry.schedule import candidates
from tilefoundry.target import cpu
from tilefoundry_nvidia.cuda.ir.tir import memory as tir_memory
from tilefoundry_nvidia.cuda.ir.tir import nn


def _analysis_metadata(result, analysis_value, metadata_type):
    assert metadata_type in result.metadata_types

    if analysis_value == "memory":
        for node in core.collect_exprs(result.function.body):
            if not isinstance(node, expr.Call):
                continue
            record = expr.get_metadata(node, analysis.MemoryMetadata)
            if access.aliased_operand(node, target.StorageOwners()) is not None:
                allocation = expr.get_metadata(result.function, analysis.AllocationSummaryMetadata)
                value = next(value for value in allocation.values if value.value == core.SSAValue(node))
                if value.aliases:
                    assert record.buffer_bytes is None
                    assert not record.offsets
                else:
                    assert record.buffer_bytes == prod(node.type.shape) * node.type.dtype.bit_width // 8
            elif isinstance(node.target, tensor.Transpose) and node.type.storage is not expr.StorageKind.RMEM:
                assert record.buffer_bytes == prod(node.type.shape) * node.type.dtype.bit_width // 8
                assert record.offsets
            if isinstance(node.target, hir.schedule.ScheduleOp) and isinstance(
                node.target.op, (memory.Copy, tir.async_copy.CopyAsync, tir_memory.CopyAsyncTensor)
            ):
                tile = prod(node.type.shape) * node.type.dtype.bit_width // 8
                assert record.operands[1].write == tile, "a copy writes its whole tile"
            if isinstance(node.target, hir.schedule.ScheduleOp) and isinstance(node.target.op, nn.TiledMma):
                for operand, moved in zip(node.args, record.operands, strict=False):
                    if operand.type.storage is expr.StorageKind.SMEM:
                        tile = prod(operand.type.shape) * operand.type.dtype.bit_width // 8
                        assert moved.read == tile, "an mma reads its whole shared tile"

    if analysis_value == "compute-cost":
        schedules = (
            node2
            for node2 in core.collect_exprs(result.function.body)
            if isinstance(node2, expr.Call) and isinstance(node2.target, hir.schedule.ScheduleOp)
        )
        assert all(
            not expr.get_metadata(node2, analysis.ComputeCostMetadata).other_ops.kinds for node2 in schedules
        )

    if analysis_value == "memory":
        placement = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
        assert placement is not None
        liveness = expr.get_metadata(result.function, analysis.LivenessMetadata)
        local = {id(node2) for node2 in core.collect_exprs(result.function.body)}
        region_windows = tuple(window for window in liveness.regions if id(window.region) in local)
        regions = tuple(window.region for window in region_windows)
        region_records = tuple(
            record
            for region in regions
            if (record := expr.get_metadata(region, analysis.RegionMemoryMetadata)) is not None
        )
        region_records += tuple(
            record
            for function in result.functions[1:]
            for region in core.collect_exprs(function.body)
            if isinstance(region, core.MeshRegion)
            and (record := expr.get_metadata(region, analysis.RegionMemoryMetadata)) is not None
        )
        _region_records(region_records, placement)
        region_rmem_peaks = tuple(
            peak.peak_bytes
            for record in region_records
            if (peak := record.peak_for("rmem")) is not None
        )
        global_rmem = placement.peak_for("rmem")
        assert (global_rmem.peak_bytes if global_rmem is not None else 0) == max(
            region_rmem_peaks, default=0
        )

        intervals = {item.value: item for item in liveness.intervals}
        loop_bounds = tuple(
            (
                intervals[core.SSAValue(loop.induction_var)].defined_at,
                max(
                    use.at
                    for use in liveness.uses
                    if any(use.value.expr is yielded for yielded in loop.yield_values)
                    and use.at < intervals[core.SSAValue(loop)].defined_at
                ),
            )
            for loop in core.collect_exprs(result.function.body)
            if isinstance(loop, core.LoopRegion)
        )

        for use in liveness.uses:
            interval = intervals[use.value]
            for phi, backedge in loop_bounds:
                if not use.synthetic and phi < use.at < backedge and interval.defined_at < phi:
                    assert interval.last_used_at >= backedge

        for interval in liveness.intervals:
            if analysis.result_copies(interval.value) == 1:
                continue
            assert (interval.defined_at, interval.last_used_at) in loop_bounds


def _region_records(records, placement):
    for record in records:
        assert record.solver_status == "feasible"
        assert record.topologies == placement.topologies
        assert record.peaks
        assert all(peak.memory_level in ("gmem", "rmem", "smem") for peak in record.peaks)
        assert not record.traffic.kinds
        assert not record.communication.kinds
        assert record.footprint is None
        assert not record.reuse_windows
        assert not record.lifetimes
        assert not record.errors
        assert not record.advisories


def _structural_layouts(program):
    structural = [
        node
        for node in core.collect_exprs(program.entry_function().body)
        if isinstance(node, expr.Call) and isinstance(node.target, (tensor.Reshape, tensor.Slice, tensor.Transpose))
    ]
    missing = [type(node.target).__name__ for node in structural if node.type.layout is None]
    assert not missing, (
        f"{len(missing)} of {len(structural)} structural calls omit layout: {missing}"
    )


def _memory_report(result, report):
    program = result.module
    mem = report["functions"][0]["function_records"]["memory"]
    peaks = {item["memory_level"]: item["peak_bytes"] for item in mem["peaks"]}
    has_smem = any(
        isinstance(node.type, types.TensorType) and node.type.storage is expr.StorageKind.SMEM
        for function in program.functions for node in core.collect_exprs(function.body)
    )
    assert ("smem" in peaks) == has_smem
    peak = expr.get_metadata(result.function, analysis.RegionMemoryMetadata).peak_for("smem")
    assert peaks.get("smem", 0) == (peak.peak_bytes if peak is not None else 0)
    assert mem["solver_status"] == "feasible"
    for row in report["functions"][0]["calls"]:
        allocation = row["memory"]
        if "operands" not in allocation:
            continue
        result = next(operand for operand in allocation["operands"] if operand["arg"] == "result")
        storage = result["type"].rsplit(" ", 1)[-1]
        offsets = allocation["offsets"]
        if storage == "rmem":
            assert offsets == []
            continue
        if storage not in {"gmem", "smem"} or allocation["buffer_bytes"] is None:
            continue
        assert offsets
        for offset in offsets:
            assert offset % 16 == 0
            assert offset + allocation["buffer_bytes"] <= peaks[storage]


def _tir_checks(lowered):
    functions = tuple(ctx.function for ctx in valuation.collect_functions(lowered).values())
    found = []
    for function in functions:
        _assert_live_smem_views_do_not_overlap(function)
        matches = _direct_operand_matches(function)
        statements = _RetainedStatements()
        statements.visit(function.body)
        if any(isinstance(stmt.callable, nn.TiledMma) for stmt in statements.statements):
            assert matches
        found.extend(matches)
    lhs = [
        captures
        for op, name, captures in found
        if isinstance(getattr(op, "atom", None), nn.Wgmma) and name == "lhs"
    ]
    assert all("a_major" in captures for captures in lhs)
    assert all("a_swizzle" in captures for captures in lhs if captures["form"].name == "SS")


def _hir_candidates(report):
    assert report["lines"]
    ops = []
    for row in report["lines"]:
        dialect, *path, name = row["op"].split(".")
        schema = op_registry.lookup(dialect, tuple(path), name)
        ops.append(expr.get_registered_name(schema.alias_of or schema.op_class))
    assert "tf.matmul" not in ops
    assert all(
        any(fit.get("default", False) for fit in row["candidates"])
        for row, op in zip(report["lines"], ops, strict=True)
        if op == "tf.reshard"
    ), "a reshard left to lowering resolves a Partial, so its reduction is the default"
    assert any(
        op
        in {
            "tf.arange",
            "tf.binary",
            "tf.cast",
            "tf.clamp",
            "tf.relu",
            "tf.reduce",
            "tf.unary",
            "tf.transpose",
        }
        for op in ops
    )


def _host_launch(lowered, function, smem_peak):
    return_type = function.return_type
    def launchable(ty):
        if isinstance(ty, types.TupleType):
            return all(launchable(field) for field in ty.fields)
        return not isinstance(ty, types.TensorType) or ty.storage in (expr.StorageKind.GMEM, expr.StorageKind.UMAT)

    launches = []
    for fn in lowered.functions:
        if isinstance(fn, core.PrimFunction) and isinstance(fn.target, cpu.Target):
            statements = _RetainedStatements()
            statements.visit(fn.body)
            launches.extend(
                stmt for stmt in statements.statements
                if isinstance(stmt.callable, tir.launch.Launch)
                and not stmt.args[0].path
                and stmt.args[0].name == function.name
            )
    if launchable(return_type):
        assert len(launches) == 1
        statements = _RetainedStatements()
        statements.visit(lowered.lookup(function.name).body)
        mbarriers = max((
            prod(stmt.args[-1].type.shape)
            for stmt in statements.statements
            if isinstance(stmt.callable, tir_memory.CopyAsyncTensorTx)
        ), default=0)
        expected = smem_peak
        if mbarriers:
            expected = -(-smem_peak // 8) * 8 + 8 * mbarriers
        assert launches[0].callable.dynamic_smem == expected
        assert isinstance(lowered.entry_function().target, cpu.Target)
    else:
        assert not launches
        assert lowered.entry == function.name


def _reload(module):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "contracts.py"
        path.write_text(inspection.as_script(module))
        return cli.load_authored_ir(f"{path}:{module.name}")


def analyzed(module, checked):
    """Check metadata, allocation and candidate invariants before finalization."""
    _structural_layouts(module)
    families = (
        ("compute-cost", analysis.ComputeCostMetadata),
        ("memory", analysis.MemoryMetadata),
        ("roofline", analysis.RooflineMetadata),
        ("performance", analysis.PerformanceSummaryMetadata),
    )
    result = analysis.analyze(*checked, analysis=tuple(name for name, _ in families))
    for name, metadata_type in families:
        _analysis_metadata(result, name, metadata_type)
    for function in result.functions[1:]:
        schedules = [
            node for node in core.collect_exprs(function.body)
            if isinstance(node, expr.Call) and isinstance(node.target, hir.schedule.ScheduleOp)
        ]
        for name, metadata_type in families:
            record_type = analysis.PerformanceMetadata if name == "performance" else metadata_type
            if schedules:
                assert any(expr.get_metadata(node, record_type) is not None for node in schedules)
    _memory_report(result, inspection.render_analysis(result).data)
    _reload(module)
    try:
        report = candidates(*checked)
    except ValueError as error:
        assert "source has no unscheduled candidate site" in str(error)
    else:
        _hir_candidates(report)
    return result


def finalized(lowered, result):
    """Check lowered operand admissions, memory lifetimes and host launch sizing."""
    rebuilt = _reload(lowered)
    before = _binding_contracts(lowered)
    after = _binding_contracts(rebuilt, rebuilt=True)
    assert before == after, "printing must preserve the number of mesh coordinates"
    _tir_checks(rebuilt)
    peak = expr.get_metadata(result.function, analysis.RegionMemoryMetadata).peak_for("smem")
    _host_launch(rebuilt, result.function, peak.peak_bytes if peak is not None else 0)


def _binding_contracts(module, *, rebuilt=False):
    """Check normalized bindings and rank-0 UMAT mesh coordinates."""
    class Bindings(core.StmtVisitor):
        def __init__(self):
            self.coordinates = 0

        def visit_LetStmt(self, stmt, ctx=None):
            value = stmt.value
            if not isinstance(value, expr.Call):
                return
            if not rebuilt and isinstance(value.target, memory.TensorView):
                layout = stmt.var.type.layout
                assert layout == types.normalize_layout(layout)
                assert value.target.layout == value.type.layout == layout
            if isinstance(value.target, dim.MeshCoord):
                self.coordinates += 1
                assert stmt.var.type == value.type
                assert value.type.shape == () and value.type.storage is expr.StorageKind.UMAT
                if rebuilt:
                    assert isinstance(value.type.layout, types.ShardLayout)
                    assert any(isinstance(attr, types.Varying) for attr in value.type.layout.attrs)

        def visit_Allocate(self, stmt, ctx=None):
            if not rebuilt:
                layout = stmt.var.type.layout
                assert layout == types.normalize_layout(layout)

    bindings = Bindings()
    for ctx in valuation.collect_functions(module).values():
        bindings.visit(ctx.function.body)
    return bindings.coordinates


def details(result):
    """Expose region peaks and candidate-site facts asserted by the schedule corpus."""
    root = result.function
    liveness = expr.get_metadata(root, analysis.LivenessMetadata)
    local = {id(node) for node in core.collect_exprs(root.body)}
    regions = {"rmem": {}, "smem": {}}
    occurrences = {}
    region_count = 0
    for window in liveness.regions:
        if id(window.region) not in local:
            continue
        key = _region_key(window.region, occurrences)
        record = expr.get_metadata(window.region, analysis.RegionMemoryMetadata)
        region_count += record is not None
        for level, peaks in regions.items():
            peak = record.peak_for(level) if record is not None else None
            if peak is not None:
                peaks[key] = peak.peak_bytes
    memory_record = expr.get_metadata(root, analysis.RegionMemoryMetadata)
    peak = memory_record.peak_for("smem")
    facts = {
        "rmem_peaks": regions["rmem"],
        "smem_peaks": regions["smem"],
        "smem_peak": peak.peak_bytes if peak is not None else None,
        "region_count": region_count,
        "lifetimes": {
            level: sorted(item.bytes for item in memory_record.lifetimes if item.memory_level == level)
            for level in ("rmem", "smem")
        },
    }
    intervals = {item.value: item for item in liveness.intervals}
    loop_bounds = [
        (
            intervals[core.SSAValue(loop.induction_var)].defined_at,
            max(
                use.at for use in liveness.uses
                if any(use.value.expr is yielded for yielded in loop.yield_values)
                and use.at < intervals[core.SSAValue(loop)].defined_at
            ),
        )
        for loop in core.collect_exprs(root.body) if isinstance(loop, core.LoopRegion)
    ]
    facts["loop_reads_outside"] = any(
        not use.synthetic and phi < use.at < backedge and intervals[use.value].defined_at < phi
        for use in liveness.uses for phi, backedge in loop_bounds
    )
    durations, mma_flops, mma_bound_by, names = {}, {}, {}, {}
    for node in core.collect_exprs(root.body):
        if not isinstance(node, expr.Call) or not isinstance(node.target, hir.schedule.ScheduleOp):
            continue
        base = expr.binding_name(node) or type(node.target.op).__name__
        ordinal = names.get(base, 0)
        names[base] = ordinal + 1
        name = base if ordinal == 0 else f"{base}#{ordinal}"
        performance = expr.get_metadata(node, analysis.PerformanceMetadata)
        if performance is not None:
            durations[name] = performance.timeline.end_ns - performance.timeline.start_ns
        if isinstance(node.target.op, nn.TiledMma):
            cost = expr.get_metadata(node, analysis.ComputeCostMetadata)
            spread = cost.flops.of("bf16") if cost is not None else None
            if spread is not None:
                mma_flops[name] = spread.logical // prod(node.target.repeat or (1,))
            if isinstance(node.target.op.atom, nn.Wgmma):
                hardware = result.module.resolve_target()
                clock = hardware.device.sm_clock_hz
                bandwidth = hardware.architecture.shared_memory_bandwidth_bytes_per_clock_per_sm
                issues = prod(node.target.repeat or (1,))
                shared_bytes = sum(
                    prod(arg.type.shape) * arg.type.dtype.bit_width // 8
                    for arg in node.args if arg.type.storage is expr.StorageKind.SMEM
                )
                tensor_ns = -(-(node.target.op.atom.bindings["n"] * issues * 1_000_000_000) // (2 * clock))
                shared_ns = -(-(shared_bytes * 1_000_000_000) // (bandwidth * clock))
                mma_bound_by[name] = "smem" if shared_ns > tensor_ns else "tensor"
    facts["durations_ns"] = durations
    facts["mma_bf16_flops_per_issue"] = mma_flops
    facts["mma_bound_by"] = mma_bound_by
    try:
        report = candidates(result.module, root)
    except ValueError as error:
        facts["candidates_available"] = False
        facts["candidates_refusal"] = str(error)
    else:
        facts["candidates_available"] = True
        matmuls = [row for row in report["lines"] if row["op"] == "tf.matmul"]
        reshards = [row for row in report["lines"] if row["op"] == "tf.reshard"]
        binary_ops = {expr.get_registered_name(math_ir.Binary(kind=kind)) for kind in expr.BinaryKind}
        assert all(row["candidates"] or row["refused"] for row in report["lines"])
        assert all(item["reason"] for row in report["lines"] for item in row["refused"])
        assert all(
            row["candidates"] or all(item["reason"].startswith("mesh:") for item in row["refused"])
            for row in reshards
        )
        facts["sites"] = {
            "target": report["target"],
            "matmuls": len(matmuls),
            "reshards": len(reshards),
            "accepted_matmuls": sum(bool(row["candidates"]) for row in matmuls),
            "binaries": sum(row["op"] in binary_ops for row in report["lines"]),
            "binaries_offered": sum(
                row["op"] in binary_ops and any(item["id"] == "T.binary" for item in row["candidates"])
                for row in report["lines"]
            ),
            "scheduled": sum(row["op"] == "tf.schedule" for row in report["lines"]),
            "reduces": sum(row["op"] == "tf.reduce" for row in report["lines"]),
            "matmul_refusals": [sorted(item["id"] for item in row["refused"]) for row in matmuls],
        }
    return facts
