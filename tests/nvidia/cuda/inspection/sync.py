# RUN: verify %s:SyncSquare
# RUN: as_script %s:SyncSquare | filecheck %s --match-full-lines --strict-whitespace
# RUN: roundtrip %s:SyncSquare

# CHECK-NOT:{{.+}}
# CHECK:from __future__ import annotations
# CHECK-EMPTY:
# CHECK-NEXT:from tilefoundry.dsl import *
# CHECK-NEXT:from tilefoundry.target import cpu
# CHECK-NEXT:from tilefoundry_nvidia import cuda
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:@module(
# CHECK-NEXT:    entry="sync_square_host",
# CHECK-NEXT:    target=cuda.Target("nvidia.h200_sxm"),
# CHECK-NEXT:    topologies=(Topology("thread", 128),),
# CHECK-NEXT:)
# CHECK-NEXT:class SyncSquare:
# CHECK-NEXT:    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
# CHECK-NEXT:    def sync_square_device(a: Tensor[(4, 32), "f32"]):
# CHECK-NEXT:        with Mesh((Topology("thread", 128),), layout=(4, 32), names=("w", "t")) as m:
# CHECK-NEXT:            view = T.tensor_view(T.ptr_of(a), layout=(4 @ m.w, 32 @ m.t))
# CHECK-NEXT:            reg = T.alloc_tensor(
# CHECK-NEXT:                tensor_type=Tensor[(4, 32), "f32", ((4 @ m.w, 32 @ m.t), (32, 1)), "rmem"]
# CHECK-NEXT:            )
# CHECK-NEXT:            T.copy(view, reg)
# CHECK-NEXT:            T.sync(m)
# CHECK-NEXT:            T.sync(m[:1])
# CHECK-NEXT:            T.sync(m[:2])
# CHECK-NEXT:            T.sync(m[2:])
# CHECK-NEXT:            T.binary(reg, reg, reg, kind=BinaryKind.MUL)
# CHECK-NEXT:            T.copy(reg, view)
# CHECK-EMPTY:
# CHECK-NEXT:    @prim_func(target=cpu.Target())
# CHECK-NEXT:    def sync_square_host(a: Tensor[(4, 32), "f32"]):
# CHECK-NEXT:        launch(sync_square_device, a, grid=(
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


@module(
    entry="sync_square_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("thread", 128),),
)
class SyncSquare:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def sync_square_device(a: Tensor[(4, 32), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(4, 32), names=("w", "t")) as m:
            view = T.tensor_view(T.ptr_of(a), layout=(4 @ m.w, 32 @ m.t))
            reg = T.alloc_tensor(
                tensor_type=Tensor[(4, 32), "f32", ((4 @ m.w, 32 @ m.t), (32, 1)), "rmem"]
            )
            T.copy(view, reg)
            T.sync(m)
            T.sync(m[:1])
            T.sync(m[:2])
            T.sync(m[2:])
            T.binary(reg, reg, reg, kind=BinaryKind.MUL)
            T.copy(reg, view)

    @prim_func(target=cpu.Target())
    def sync_square_host(a: Tensor[(4, 32), "f32"]):
        launch(sync_square_device, a, grid=(
        1,
        1,
        1,
    ), block=(
        128,
        1,
        1,
    ))
