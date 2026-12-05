"""A hand-written TIR kernel that issues two SM80 MMA atoms on windows of one accumulator.

The accumulator numbers the n block before the registers inside one atom, so the registers of
one atom are not a run of the accumulator's. Each atom takes a view of its window.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="mm_host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowsNumberedApart:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def mm_device(
        a: Tensor[(16, 16), "bf16"],
        b0: Tensor[(16, 8), "bf16"],
        b1: Tensor[(16, 8), "bf16"],
        c: Tensor[(16, 16), "f32"],
    ):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            a_view = T.tensor_view(T.ptr_of(a), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            b0_view = T.tensor_view(T.ptr_of(b0), layout=(2, 4 @ _warp.warp, 2, 8 @ _warp.lane))
            b1_view = T.tensor_view(T.ptr_of(b1), layout=(2, 4 @ _warp.warp, 2, 8 @ _warp.lane))
            a_frag = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "bf16",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (128, 16, 8, 2, 1)),
                    "rmem",
                ]
            )
            b0_frag = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 8),
                    "bf16",
                    ((2, 4 @ _warp.warp, 2, 8 @ _warp.lane), (64, 16, 8, 1)),
                    "rmem",
                ]
            )
            b1_frag = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 8),
                    "bf16",
                    ((2, 4 @ _warp.warp, 2, 8 @ _warp.lane), (64, 16, 8, 1)),
                    "rmem",
                ]
            )
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "f32",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (128, 16, 1, 4, 2)),
                    "rmem",
                ]
            )
            T.copy(a_view, a_frag)
            T.copy(b0_view, b0_frag)
            T.copy(b1_view, b1_frag)
            T.fill(acc, 0.0)
            acc0 = T.tensor_view(
                T.ptr_of(acc[0:16, 0:8]),
                layout=((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)),
            )
            T.tiled_mma(acc0, a_frag, b0_frag, atom=T.cuda.sm80.Mma())
            acc1 = T.tensor_view(
                T.ptr_of(acc[0:16, 8:16]),
                layout=((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)),
            )
            T.tiled_mma(acc1, a_frag, b1_frag, atom=T.cuda.sm80.Mma())
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def mm_host(
        a: Tensor[(16, 16), "bf16"],
        b0: Tensor[(16, 8), "bf16"],
        b1: Tensor[(16, 8), "bf16"],
        c: Tensor[(16, 16), "f32"],
    ):
        launch(mm_device, a, b0, b1, c, grid=(1, 1, 1), block=(32, 1, 1))
