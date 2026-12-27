# RUN: verify %s:AsyncStage
# RUN: as_script %s:AsyncStage | filecheck %s --match-full-lines --strict-whitespace
# RUN: roundtrip %s:AsyncStage

# CHECK-NOT:{{.+}}
# CHECK:from __future__ import annotations
# CHECK-EMPTY:
# CHECK-NEXT:from tilefoundry.dsl import *
# CHECK-NEXT:from tilefoundry.target import cpu
# CHECK-NEXT:from tilefoundry_nvidia import cuda
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:@module(
# CHECK-NEXT:    entry="async_stage_host",
# CHECK-NEXT:    target=cuda.Target("nvidia.h200_sxm"),
# CHECK-NEXT:    topologies=(Topology("thread", 128),),
# CHECK-NEXT:)
# CHECK-NEXT:class AsyncStage:
# CHECK-NEXT:    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
# CHECK-NEXT:    def async_stage_device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
# CHECK-NEXT:        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as m:
# CHECK-NEXT:            a_view = T.tensor_view(T.ptr_of(a), layout=(128 @ m.t, 4))
# CHECK-NEXT:            shared = T.alloc_tensor(tensor_type=Tensor[(128, 4), "f32", "smem"])
# CHECK-NEXT:            shared_view = T.tensor_view(T.ptr_of(shared), layout=(128 @ m.t, 4))
# CHECK-NEXT:            b_view = T.tensor_view(T.ptr_of(b), layout=(128 @ m.t, 4))
# CHECK-NEXT:            T.copy_async(a_view, shared_view)
# CHECK-NEXT:            T.cp_async_commit()
# CHECK-NEXT:            T.cp_async_wait(n=0)
# CHECK-NEXT:            T.sync(m)
# CHECK-NEXT:            T.copy(shared_view, b_view)
# CHECK-EMPTY:
# CHECK-NEXT:    @prim_func(target=cpu.Target())
# CHECK-NEXT:    def async_stage_host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
# CHECK-NEXT:        launch(async_stage_device, a, b, grid=(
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
    entry="async_stage_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("thread", 128),),
)
class AsyncStage:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def async_stage_device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), layout=(128,), names=("t",)) as m:
            a_view = T.tensor_view(T.ptr_of(a), layout=(128 @ m.t, 4))
            shared = T.alloc_tensor(tensor_type=Tensor[(128, 4), "f32", "smem"])
            shared_view = T.tensor_view(T.ptr_of(shared), layout=(128 @ m.t, 4))
            b_view = T.tensor_view(T.ptr_of(b), layout=(128 @ m.t, 4))
            T.copy_async(a_view, shared_view)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            T.copy(shared_view, b_view)

    @prim_func(target=cpu.Target())
    def async_stage_host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(async_stage_device, a, b, grid=(
        1,
        1,
        1,
    ), block=(
        128,
        1,
        1,
    ))
