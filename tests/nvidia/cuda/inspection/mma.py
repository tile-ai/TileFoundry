# RUN: verify %s:MmHandwritten
# RUN: as_script %s:MmHandwritten | filecheck %s --match-full-lines --strict-whitespace
# RUN: roundtrip %s:MmHandwritten

# CHECK-NOT:{{.+}}
# CHECK:from __future__ import annotations
# CHECK-EMPTY:
# CHECK-NEXT:from tilefoundry.dsl import *
# CHECK-NEXT:from tilefoundry.target import cpu
# CHECK-NEXT:from tilefoundry_nvidia import cuda
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:@module(entry="mm_host", target=cuda.Target("nvidia.h200_sxm"))
# CHECK-NEXT:class MmHandwritten:
# CHECK-NEXT:    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
# CHECK-NEXT:    def mm_device(
# CHECK-NEXT:        a: Tensor[(16, 16), "bf16"], b: Tensor[(16, 8), "bf16"], c: Tensor[(16, 8), "f32"]
# CHECK-NEXT:    ):
# CHECK-NEXT:        with Mesh(
# CHECK-NEXT:            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
# CHECK-NEXT:        ) as _warp:
# CHECK-NEXT:            a_view = T.tensor_view(T.ptr_of(a), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
# CHECK-NEXT:            b_view = T.tensor_view(T.ptr_of(b), layout=(2, 4 @ _warp.warp, 2, 8 @ _warp.lane))
# CHECK-NEXT:            a_frag = T.alloc_tensor(
# CHECK-NEXT:                tensor_type=Tensor[
# CHECK-NEXT:                    (16, 16),
# CHECK-NEXT:                    "bf16",
# CHECK-NEXT:                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (128, 16, 8, 2, 1)),
# CHECK-NEXT:                    "rmem",
# CHECK-NEXT:                ]
# CHECK-NEXT:            )
# CHECK-NEXT:            b_frag = T.alloc_tensor(
# CHECK-NEXT:                tensor_type=Tensor[
# CHECK-NEXT:                    (16, 8),
# CHECK-NEXT:                    "bf16",
# CHECK-NEXT:                    ((2, 4 @ _warp.warp, 2, 8 @ _warp.lane), (64, 16, 8, 1)),
# CHECK-NEXT:                    "rmem",
# CHECK-NEXT:                ]
# CHECK-NEXT:            )
# CHECK-NEXT:            acc = T.alloc_tensor(
# CHECK-NEXT:                tensor_type=Tensor[
# CHECK-NEXT:                    (16, 8), "f32", ((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)), "rmem"
# CHECK-NEXT:                ]
# CHECK-NEXT:            )
# CHECK-NEXT:            T.copy(a_view, a_frag)
# CHECK-NEXT:            T.copy(b_view, b_frag)
# CHECK-NEXT:            T.fill(acc, 0.0)
# CHECK-NEXT:            T.tiled_mma(acc, a_frag, b_frag, atom=T.cuda.sm80.Mma())
# CHECK-NEXT:            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 4 @ _warp.warp, 2))
# CHECK-NEXT:            T.copy(acc, c_view)
# CHECK-EMPTY:
# CHECK-NEXT:    @prim_func(target=cpu.Target())
# CHECK-NEXT:    def mm_host(a: Tensor[(16, 16), "bf16"], b: Tensor[(16, 8), "bf16"], c: Tensor[(16, 8), "f32"]):
# CHECK-NEXT:        launch(mm_device, a, b, c, grid=(
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:    ), block=(
# CHECK-NEXT:        32,
# CHECK-NEXT:        1,
# CHECK-NEXT:        1,
# CHECK-NEXT:    ))
# CHECK-NOT:{{.+}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="mm_host", target=cuda.Target("nvidia.h200_sxm"))
class MmHandwritten:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def mm_device(
        a: Tensor[(16, 16), "bf16"], b: Tensor[(16, 8), "bf16"], c: Tensor[(16, 8), "f32"]
    ):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            a_view = T.tensor_view(T.ptr_of(a), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            b_view = T.tensor_view(T.ptr_of(b), layout=(2, 4 @ _warp.warp, 2, 8 @ _warp.lane))
            a_frag = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "bf16",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (128, 16, 8, 2, 1)),
                    "rmem",
                ]
            )
            b_frag = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 8),
                    "bf16",
                    ((2, 4 @ _warp.warp, 2, 8 @ _warp.lane), (64, 16, 8, 1)),
                    "rmem",
                ]
            )
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 8), "f32", ((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)), "rmem"
                ]
            )
            T.copy(a_view, a_frag)
            T.copy(b_view, b_frag)
            T.fill(acc, 0.0)
            T.tiled_mma(acc, a_frag, b_frag, atom=T.cuda.sm80.Mma())
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def mm_host(a: Tensor[(16, 16), "bf16"], b: Tensor[(16, 8), "bf16"], c: Tensor[(16, 8), "f32"]):
        launch(mm_device, a, b, c, grid=(
        1,
        1,
        1,
    ), block=(
        32,
        1,
        1,
    ))
