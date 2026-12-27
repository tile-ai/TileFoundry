"""Emit CUDA Copy in a host entry or a device execution mesh."""

from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr, types
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context


@codegen.register(target.Target, memory.Copy)
def emit(stmt, ctx: context.Context) -> None:
    source, destination = stmt.args
    if isinstance(ctx, codegen.cpu.Context):
        if any(value.type.storage is not expr.StorageKind.GMEM or value.type.layout != types.Layout(value.type.shape) for value in stmt.args):
            raise NotImplementedError("CUDA host Copy requires whole compact global tensors")
        ctx.includes.add("cuda_runtime_api.h")
        bits = source.type.dtype.bit_width
        bytes_ = f"(({source.name}.numel() * {bits} + 7) / 8)"
        with ctx.cpp_scope(f"if (cudaError_t status = cudaMemcpyAsync({destination.name}.data_ptr(), {source.name}.data_ptr(), {bytes_}, cudaMemcpyDeviceToDevice, nullptr); status != cudaSuccess)"):
            ctx.emit(f'TVM_FFI_THROW(RuntimeError) << "tilefoundry: copying to {destination.name} failed: " << cudaGetErrorString(status);')
    else:
        if not ctx.mesh_scopes:
            raise NotImplementedError("CUDA device Copy requires an execution mesh")
        ctx.emit_call("tilefoundry::ops::copy", source, destination)


__all__ = []
