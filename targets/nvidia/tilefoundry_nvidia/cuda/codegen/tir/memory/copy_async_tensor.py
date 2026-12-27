"""Translate explicit tensor maps and TMA instructions; lowering owns their checks."""

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry.target import cpu
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import abi
from tilefoundry_nvidia.cuda.codegen.tir import mbarrier, stmts
from tilefoundry_nvidia.cuda.ir.tir import memory


@codegen.register(cpu.Target, memory.TensorMap)
def emit_map(node, ctx):
    cpp_type = abi.OBJECT_CPP[node.type.kind]
    ctx.declare_object_type(node.type.kind, f"alignas(64) {cpp_type}", "tilefoundry/runtime/cuda/host/tensor_map.h")
    op = node.target
    name = expr.binding_name(node) or f"tensor_map_{ctx.next_id()}"
    def values(entries):
        return "{" + ", ".join(str(entry) if isinstance(entry, int) else ctx.scalar(entry) for entry in entries) + "}"
    bits = 0 if op.swizzle is None else op.swizzle.bits
    return (
        f"[&]() {{ alignas(64) {cpp_type} map; try {{ "
        f"tilefoundry::cuda::encode_tensor_map(&map, tilefoundry::cuda::DType::{node.args[0].type.dtype.name}, "
        f"{node.args[0].name}.data_ptr(), {values(op.layout.shape)}, {values(op.layout.strides)}, {values(op.box)}, {bits}); "
        f'}} catch (const std::exception& error) {{ throw std::runtime_error("tensor map {name}: " + std::string(error.what())); }} return map; }}()'
    )


@codegen.register(target.Target, memory.CopyAsyncTensorTx)
@codegen.register(target.Target, memory.CopyAsyncTensorStore)
@codegen.register(target.Target, memory.CopyReduceAsyncTensorStore)
def emit(stmt, ctx):
    mesh = stmts.render_mesh_type(ctx.mesh_scopes[-1].mesh, ctx)
    rank = len(memory.copy_async_tensor.tensor_map_box(stmt.args[2].type)[0])
    name = {memory.CopyAsyncTensorTx: "copy_async_tensor_tx", memory.CopyAsyncTensorStore: "copy_async_tensor_store", memory.CopyReduceAsyncTensorStore: "copy_reduce_async_tensor_store"}[type(stmt.callable)]
    args = (ctx.expr(stmt.args[0]), ctx.scalar(stmt.args[1]), *stmt.args[2:])
    if isinstance(stmt.callable, memory.CopyAsyncTensorTx):
        args = (*args[:3], f"reinterpret_cast<uint64_t*>({mbarrier.barrier_word(args[3], ctx)})")
    ctx.emit_call(f"tilefoundry::ops::{name}<{mesh}, {rank}>", *args)


@codegen.register(target.Target, memory.CopyAsyncTensor)
@codegen.register(target.Target, memory.CopyReduceAsyncTensor)
def refuse(stmt, ctx):
    raise NotImplementedError("HIR TMA instructions require lowering to T.cuda.copy_async_tensor_tx, T.cuda.copy_async_tensor_store or T.cuda.copy_reduce_async_tensor_store")


__all__: list[str] = []
