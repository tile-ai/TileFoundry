"""The CUDA Reduce emitter handles a symbolic mode with a unit factor."""

from tilefoundry.dsl import DType, Layout, TensorType
from tilefoundry.ir import core, expr, tir
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import codegen as cuda_codegen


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
    emitter = cuda_codegen.CudaEmitter(target=cuda.Target("nvidia.h200_sxm"))
    ctx = emitter.context()
    emitter.visit(stmt, ctx)

    assert (
        "tilefoundry::ops::reduce<tilefoundry::primitive::add_op, cute::tuple<cute::Int<0>>>("
        in ctx.source()
    )
