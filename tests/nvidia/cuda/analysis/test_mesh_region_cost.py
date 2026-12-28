"""Execution regions turn one unit's work into whole-scope cost."""

from __future__ import annotations

from pathlib import Path

from tilefoundry import analysis, cli
from tilefoundry.ir import core, expr
from tilefoundry.ir.hir import math

ANALYSIS = Path(__file__).parents[1] / "Inputs" / "analysis"


def test_region_calls_priced_per_position() -> None:
    """Stepping into occurrences preserves repetition and counts the escaped value once."""
    region_boundaries = Path(__file__).parents[1] / "analysis/region_boundaries.py"
    RegionBoundaries = cli.load_authored_ir(f"{region_boundaries}:RegionBoundaries")
    helper = analysis.analyze(
        *analysis.check_program(RegionBoundaries, RegionBoundaries.lookup("helper"), topology="thread"),
        analysis="compute-cost",
        topology="thread",
    )
    helper_record = expr.get_metadata(helper.function, analysis.ComputeCostMetadata)
    assert helper_record is not None
    helper_flops = analysis.shares(helper_record.flops, helper_record.topologies)["f32"]
    assert helper_flops == 8

    result = analysis.analyze(
        *analysis.check_program(RegionBoundaries, RegionBoundaries.entry_function(), topology="thread"),
        analysis=("compute-cost", "memory"),
        topology="thread",
    )
    record = expr.get_metadata(result.function, analysis.ComputeCostMetadata)
    assert record is not None
    assert analysis.shares(record.flops, record.topologies)["f32"] == 40
    assert analysis.shares(record.flops, record.topologies, "thread")["f32"] == 6
    moved = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
    assert {
        level: spread.total.total_bytes for level, spread in moved.traffic.kinds
    } == {"gmem": 384, "smem": 64, "rmem": 720}
    binaries = [
        expr.get_metadata(node, analysis.ComputeCostMetadata)
        for function in result.functions
        for node in core.collect_exprs(function.body)
        if isinstance(node, expr.Call) and isinstance(node.target, math.Binary)
    ]
    binary_flops = sorted(analysis.shares(item.flops, item.topologies)["f32"] for item in binaries)
    assert binary_flops == [8, helper_flops * 2, 16]


def test_index_add_into_a_split_table_charges_each_gpu_its_columns() -> None:
    """A table split off the indexed axis: each of two GPUs adds the rows into half the columns."""
    path = Path(__file__).parents[1] / "analysis/index_write_split.py"
    module = cli.load_authored_ir(f"{path}:IndexAddColumns")
    result = analysis.analyze(*analysis.check_program(module, module.entry_function()), analysis="compute-cost")
    record = expr.get_metadata(result.function, analysis.ComputeCostMetadata)
    assert analysis.shares(record.flops, record.topologies, "gpu")["f32"] == 9
