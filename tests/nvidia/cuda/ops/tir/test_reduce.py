"""Every reduce tier in one kernel, each forced there by its layouts alone.

See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
"""

from __future__ import annotations

from pathlib import Path

from tilefoundry import cli
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, tir
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen

SCHEDULE_TIR = Path(__file__).parents[2] / "schedule"
_CUDA = cuda.Target("nvidia.h200_sxm")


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
