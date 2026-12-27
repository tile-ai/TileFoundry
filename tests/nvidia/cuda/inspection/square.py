# RUN: verify %s:TirSquare
# RUN: as_script %s:TirSquare | filecheck %s --match-full-lines --strict-whitespace
# RUN: roundtrip %s:TirSquare

# CHECK-NOT:{{.+}}
# CHECK:from __future__ import annotations
# CHECK-EMPTY:
# CHECK-NEXT:from tilefoundry.dsl import *
# CHECK-NEXT:from tilefoundry.target import cpu
# CHECK-NEXT:from tilefoundry_nvidia import cuda
# CHECK-EMPTY:
# CHECK-NEXT:_S = DimVar("S", 1, 255)
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:@module(
# CHECK-NEXT:    entry="square_host",
# CHECK-NEXT:    target=cuda.Target("nvidia.h200_sxm"),
# CHECK-NEXT:    topologies=(Topology("thread", 128),),
# CHECK-NEXT:)
# CHECK-NEXT:class TirSquare:
# CHECK-NEXT:    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
# CHECK-NEXT:    def square_device(x: Tensor[(_S,), "f32"]):
# CHECK-NEXT:        pass
# CHECK-EMPTY:
# CHECK-NEXT:    @square_device.specialize(pattern.Range("S", 1, 127))
# CHECK-NEXT:    def square_small(x: Tensor[(_S,), "f32"]):
# CHECK-NEXT:        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
# CHECK-NEXT:            for index in range(thread.t, shape_of(x, axis=0), 128):
# CHECK-NEXT:                view = T.tensor_view(T.ptr_of(x[index:index + 1]), layout=(1,), shape=(1,))
# CHECK-NEXT:                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
# CHECK-NEXT:                for phase in range(0, 2, 1):
# CHECK-NEXT:                    if phase < 1:
# CHECK-NEXT:                        T.copy(view, reg)
# CHECK-NEXT:                    else:
# CHECK-NEXT:                        T.binary(reg, reg, reg, kind=BinaryKind.MUL)
# CHECK-NEXT:                        T.copy(reg, view)
# CHECK-NEXT:            T.sync(thread)
# CHECK-EMPTY:
# CHECK-NEXT:    @square_device.specialize(pattern.Range("S", 128, 255))
# CHECK-NEXT:    def square_large(x: Tensor[(_S,), "f32"]):
# CHECK-NEXT:        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as thread:
# CHECK-NEXT:            for index in range(thread.t, shape_of(x, axis=0), 128):
# CHECK-NEXT:                view = T.tensor_view(T.ptr_of(x[index:index + 1]), layout=(1,), shape=(1,))
# CHECK-NEXT:                reg = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", "rmem"])
# CHECK-NEXT:                for phase in range(0, 2, 1):
# CHECK-NEXT:                    if phase < 1:
# CHECK-NEXT:                        T.copy(view, reg)
# CHECK-NEXT:                    else:
# CHECK-NEXT:                        T.binary(reg, reg, reg, kind=BinaryKind.MUL)
# CHECK-NEXT:                        T.copy(reg, view)
# CHECK-NEXT:            T.sync(thread)
# CHECK-EMPTY:
# CHECK-NEXT:    @prim_func(target=cpu.Target())
# CHECK-NEXT:    def square_host(x: Tensor[(_S,), "f32"]):
# CHECK-NEXT:        launch(square_device, x, grid=(
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:    ), block=(
# CHECK-NEXT:        128,
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:    ))
# CHECK-NOT:{{.+}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_S = DimVar("S", 1, 255)


@module(
    entry="square_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("thread", 128),),
)
class TirSquare:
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
