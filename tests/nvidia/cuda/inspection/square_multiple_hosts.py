# RUN: emit %s:TirSquareMultipleHosts --contracts
# RUN: verify %s:TirSquareMultipleHosts
# RUN: roundtrip %s:TirSquareMultipleHosts
# RUN: execute %s:TirSquareMultipleHosts %s:Reference --writes x --dim S=128
# RUN: execute %s:TirSquareMultipleHosts.secondary_host %s:Reference --writes x --dim S=128

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_S = DimVar("S", 1, 255)
S = DimVar("S", 1, 255)

@module(entry="square_host", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 128),))
class TirSquareMultipleHosts:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def square_device(x: Tensor[(_S,), "f32"]):
        pass

    @square_device.specialize(pattern.Range("S", 1, 127))
    def square_small(x: Tensor[(_S,), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            for index in range(thread.t, shape_of(x, axis=0), 128):
                view = T.tensor_view(T.ptr_of(x[index:index + 1]), layout=(1,), shape=(1,))
                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
                for phase in range(0, 2, 1):
                    if phase < 1:
                        T.copy(view, reg)
                    else:
                        T.binary(reg, reg, reg, kind=BinaryKind.MUL)
                        T.copy(reg, view)
            T.sync(thread)

    @square_device.specialize(pattern.Range("S", 128, 255))
    def square_large(x: Tensor[(_S,), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
            for index in range(thread.t, shape_of(x, axis=0), 128):
                view = T.tensor_view(T.ptr_of(x[index:index + 1]), layout=(1,), shape=(1,))
                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
                for phase in range(0, 2, 1):
                    if phase < 1:
                        T.copy(view, reg)
                    else:
                        T.binary(reg, reg, reg, kind=BinaryKind.MUL)
                        T.copy(reg, view)
            T.sync(thread)

    @prim_func(target=cpu.Target())
    def secondary_host(x: Tensor[(_S,), "f32"]):
        launch(square_device, x, grid=(
        1,
        1,
        1,
    ), block=(
        128,
        1,
        1,
    ))

    @prim_func(target=cpu.Target())
    def square_host(x: Tensor[(_S,), "f32"]):
        launch(square_device, x, grid=(
        1,
        1,
        1,
    ), block=(
        128,
        1,
        1,
    ))

@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        x: Tensor[(S,), "f32"]
    ) -> Tensor[(S,), "f32"]:
        v0 = tf.mul(x, x)
        return v0
