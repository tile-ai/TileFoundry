"""Which shares of an operand some executing thread must do, and which threads a slice keeps.

See [analysis §1](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/analysis.md#1-sync).
"""

from __future__ import annotations

import pytest

from tilefoundry.ir import expr, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import analysis as cuda_analysis

OWNERS = cuda.Target("nvidia.h200_sxm").storage_owners
THREADS = types.Topology("thread", 128)
FLAT = types.Mesh((THREADS,), types.Layout((128,)))
HALF = types.Mesh((THREADS,), types.Layout((64,)))
MANY = (1 << 21) + 2
CTAS = types.Mesh((types.Topology("cta", MANY),), types.Layout((MANY,)))


def _need(attr, mesh=HALF, topology="thread", storage=expr.StorageKind.RMEM) -> cuda_analysis.Need:
    """The need of a 64-value operand whose one mesh axis, of 64 threads by default, is *attr*."""
    layout = types.ShardLayout.from_logical((64,), mesh, (attr,), storage=storage, owners=OWNERS)
    tensor = types.TensorType(shape=(64,), dtype=expr.DType.f32, layout=layout, storage=storage)
    (need,) = cuda_analysis.operand_needs((tensor,), topology, OWNERS)
    return need


@pytest.mark.parametrize(
    ("attr", "left"),
    [(types.S(0), 32), (types.P("sum"), 32), (types.V(), 32), (types.B(), 0)],
    ids=["split", "partial", "varying", "broadcast"],
)
def test_threads_0_to_31_leave_what_each_state_needs_of_the_rest(attr, left):
    assert cuda_analysis.missing(_need(attr), "thread", frozenset(range(32))) == left


def test_one_thread_does_a_broadcast_operand():
    assert cuda_analysis.missing(_need(types.B()), "thread", frozenset({40})) == 0


def test_a_state_with_no_rule_is_unproven():
    class Other(types.ShardAttr):
        pass

    layout = types.ShardLayout(types.Layout((64,)), (Other(),), HALF)
    tensor = types.TensorType(shape=(64,), dtype=expr.DType.f32, layout=layout, storage=expr.StorageKind.RMEM)
    with pytest.raises(cuda_analysis.UnprovenError, match="has a thread state"):
        cuda_analysis.operand_needs((tensor,), "thread", OWNERS)


def test_two_slices_keep_the_run_both_hold():
    kept = cuda_analysis.within((FLAT[0:32], FLAT[16:48]), "thread")
    assert kept == range(16, 32)
    lanes = cuda_analysis.Need(types.Mesh((THREADS,), types.Layout((32,))), (0,), "lanes")
    assert cuda_analysis.missing(lanes, "thread", kept) == 16


@pytest.mark.parametrize(
    ("mesh", "units", "left"),
    [
        (CTAS, range(1, (1 << 20) + 2), 0),
        (CTAS, range(0), 1),
        (CTAS[0 : (1 << 20) + 2], range(1, (1 << 20) + 3), 0),
        (CTAS[0 : (1 << 20) + 2], range((1 << 20) + 2, MANY), 1),
    ],
    ids=["repeated", "repeated-on-none", "slice-met", "slice-missed"],
)
def test_more_ctas_than_listed_do_a_broadcast_operand_if_one_reads_it(mesh, units, left):
    need = _need(types.B(), mesh, "cta", expr.StorageKind.SMEM)
    assert cuda_analysis.missing(need, "cta", units) == left


def test_a_run_shorter_than_a_repeated_mesh_does_a_share_per_cta():
    need = _need(types.V(), CTAS, "cta", expr.StorageKind.SMEM)
    assert cuda_analysis.missing(need, "cta", range((1 << 20) + 1)) == MANY - (1 << 20) - 1


@pytest.mark.parametrize(
    ("layout", "threads"),
    [(types.Layout((2, 2), (4, 1)), {0, 1, 4, 5}), (types.Layout((2, 2), (3, 2)), {0, 2})],
    ids=["compact", "not-compact"],
)
def test_a_slice_keeps_the_threads_contains_admits(layout, threads):
    """A slice keeps the threads whose coordinates ``(id // stride) % extent`` map back to them."""
    mesh = types.Mesh((THREADS,), types.ComposedLayout(None, 0, layout))
    assert cuda_analysis.within((mesh,), "thread") == frozenset(threads)


@pytest.mark.parametrize(
    "layout",
    [
        types.ComposedLayout(None, expr.DimVar("offset", 0, 96), types.Layout((32,))),
        types.ComposedLayout(None, 0, types.Layout((expr.DimVar("size", 1, 128),))),
    ],
    ids=["offset", "size"],
)
def test_a_slice_with_a_dynamic_offset_or_size_is_unproven(layout):
    with pytest.raises(cuda_analysis.UnprovenError):
        cuda_analysis.within((types.Mesh((THREADS,), layout),), "thread")
