"""Every reduce tier in one kernel, each forced there by its layouts alone.

See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
"""

from __future__ import annotations

from pathlib import Path

import isl
import pytest

from tilefoundry import cli
from tilefoundry.dsl import *
from tilefoundry.interfaces import schedule
from tilefoundry.ir import core, dim, expr, tir, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen

SCHEDULE_TIR = Path(__file__).parents[2] / "schedule"
_CUDA = cuda.Target("nvidia.h200_sxm")
_THREADS_128 = Mesh((Topology("thread", 128),), Layout((128,), (1,)), ("t",))


def _split(shape: tuple, axis: int):
    """A source cut along *axis* over the 128-thread mesh."""
    strides = (shape[1], 1)
    return TensorType.from_shape(
        shape,
        DType.f32,
        storage="rmem",
        layout=ShardLayout(Layout(shape, strides), (Split(axis),), _THREADS_128),
    )


def _replicated(shape: tuple, storage: str = "rmem"):
    return TensorType.from_shape(
        shape,
        DType.f32,
        storage=storage,
        layout=ShardLayout(Layout(shape, types.compact_row_major(shape)), (types.Broadcast(),), _THREADS_128),
    )


@pytest.mark.parametrize(
    ("operands", "axes"),
    [
        pytest.param(
            (_split((128, 8), 0), _replicated((1, 8)), _replicated((128,), "smem")),
            (0,),
            id="split_axis_0_wider_workspace",
        ),
        pytest.param(
            (_split((8, 128), 1), _replicated((8, 1)), _replicated((4,), "smem")),
            (1,),
            id="split_axis_1",
        ),
    ],
)
def test_workspace_holds_slot_per_warp(operands, axes) -> None:
    """A workspace is shared memory with one slot per warp of the source's mesh.

    What every source coordinate reaches there is those slots, all of them and
    no others, however wide the workspace was allocated: which warp posts its
    partial where is the runtime's choice, not a coordinate of the source.
    """
    op = tir.reduce.Reduce(axes=axes, keepdim=True, kind=expr.ReduceKind.MEAN)
    reached = schedule.operand_relations(op, operands)[2].relation
    source = dim.shape_to_isl_set(tuple(operands[0].shape), {})
    assert reached.is_equal(isl.map.from_domain_and_range(source, isl.set("{ [s] : 0 <= s < 4 }")))


def test_reduce_codegen_ignores_unit_factor_of_symbolic_mode() -> None:
    """Emit the raw symbolic layout that authored TIR rejects before codegen."""
    extent = expr.DimVar("M", 1, 64) * expr.DimVar("N", 1, 32)
    source_type = TensorType.from_shape(
        (extent, 64),
        DType.f32,
        storage="gmem",
        layout=Layout(((1, extent), 64), ((0, 64), 1)),
    )
    dest_type = TensorType.from_shape((1, 64), DType.f32, storage="gmem")
    stmt = core.Evaluate(
        callable=tir.reduce.Reduce(axes=(0,), keepdim=True, kind=expr.ReduceKind.SUM),
        args=(expr.Var(type=source_type, name="src"), expr.Var(type=dest_type, name="dst")),
    )
    emitter = cuda_codegen.CudaEmitter(target=_CUDA)
    ctx = emitter.context()
    emitter.visit(stmt, ctx)

    assert (
        "tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<0>>>("
        in ctx.source()
    )


def test_sparse_decode_reduces_all_column_modes() -> None:
    """Factored softmax reductions in sparse_decode emit all three column modes."""
    module = cli.load_authored_ir(f"{SCHEDULE_TIR / 'tir_sparse_decode.py'}:SparseDecode")
    emitter = cuda_codegen.CudaEmitter(target=_CUDA)
    ctx = emitter.context()

    def walk(stmt) -> None:
        if isinstance(stmt, core.Evaluate) and isinstance(stmt.callable, tir.reduce.Reduce):
            emitter.visit(stmt, ctx)
            return
        body = getattr(stmt, "body", None)
        if isinstance(body, tuple):
            for child in body:
                walk(child)
        elif body is not None:
            walk(body)

    walk(module.lookup("gemm").body)
    lines = ctx.source().strip().splitlines()
    assert len(lines) == 4
    for kind, pair in zip(("max_op", "add_op"), (lines[:2], lines[2:]), strict=True):
        prefix = f"tilefoundry::ops::reduce<tilefoundry::primitive::{kind}, "
        assert prefix + "cute::tuple<cute::Int<3>, cute::Int<4>, cute::Int<5>>>(" in pair[0]
        assert prefix + "cute::tuple<>>(" in pair[1]
