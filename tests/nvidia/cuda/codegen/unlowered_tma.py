# RUN: roundtrip %s:Load
# RUN: not emit %s:Load 2>&1 | filecheck %s
# RUN: not emit %s:ReduceStore 2>&1 | filecheck %s
# CHECK: HIR TMA instructions require lowering to T.cuda.copy_async_tensor_tx, T.cuda.copy_async_tensor_store or T.cuda.copy_reduce_async_tensor_store

"""CUDA emission diagnoses legal tensor transfers that still lack tensor maps."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPS = (Topology("cta", 2), Topology("thread", 32))


@module(entry="host", target=_TARGET, topologies=_TOPS)
class Load:
    @prim_func(target=_TARGET, output_count=0)
    def kernel(x: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as _blocks:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                held = T.alloc_tensor(tensor_type=Tensor[(64, 64), "f32", "smem"])
                T.copy_async_tensor(x, held)

    @prim_func(target=cpu.Target(), output_count=0)
    def host(x: Tensor[(64, 64), "f32"]):
        launch(kernel, x, grid=(2, 1, 1), block=(32, 1, 1))


@module(entry="host", target=_TARGET, topologies=_TOPS)
class ReduceStore:
    @prim_func(target=_TARGET)
    def kernel(out: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("block",)) as blocks:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                held = T.alloc_tensor(
                    tensor_type=Tensor[(64, 64), "f32", (64, 64) @ {blocks.block @ P("sum")}, "smem"]
                )
                T.copy_reduce_async_tensor(held, out)

    @prim_func(target=cpu.Target())
    def host(out: Tensor[(64, 64), "f32"]):
        launch(kernel, out, grid=(2, 1, 1), block=(32, 1, 1))
