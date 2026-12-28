"""Physical span and complete-coverage checks over plain layout and relation data."""

import isl

from tilefoundry import analysis
from tilefoundry.ir import expr, types


def test_a_repeated_row_has_only_one_rows_physical_span() -> None:
    layout = types.Layout((2, 4), (0, 1))
    held = types.TensorType((2, 4), expr.DType.f32, layout, expr.StorageKind.SMEM)
    assert analysis.storage_bytes(held) == 4 * 4


def test_storage_span_without_a_selected_topology_includes_every_unit() -> None:
    topologies = (types.Topology("cta", 2), types.Topology("thread", 4))
    mesh = types.Mesh(topologies, layout=(2, 4), names=("block", "lane"))
    layout = types.Layout((2, 4, 3), (100, 8, 1))
    shard = types.ShardLayout(layout, (types.Split(0), types.Split(1)), mesh)
    held = types.TensorType((2, 4, 3), expr.DType.f32, shard, expr.StorageKind.SMEM)
    assert analysis.storage_bytes(held, topologies=topologies) == (100 + 3 * 8 + 3) * 4


def test_union_coverage_does_not_prove_complete_writes_per_iteration() -> None:
    """Complementary partial writes cannot justify destructive result aliasing."""
    outputs = isl.map(
        "[iteration] -> { [element] -> [element] : "
        "0 <= iteration <= 1 and "
        "((iteration = 0 and 0 <= element <= 1) or "
        "(iteration = 1 and 2 <= element <= 3)) }"
    )
    result_box = isl.set("{ [element] : 0 <= element <= 3 }")
    iterations = isl.set("[iteration] -> { : 0 <= iteration <= 1 }")
    full_result = isl.set(
        "[iteration] -> { [element] : 0 <= iteration <= 1 and 0 <= element <= 3 }"
    )

    assert outputs.range().project_out(isl.dim_type.PARAM, 0, 1).is_equal(result_box)
    assert not analysis.covers_result(outputs.domain(), full_result, outputs, iterations, result_box)
