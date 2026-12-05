"""Hand-written TIR kernels that view a window of one accumulator off its registers.

The accumulator numbers its registers so the first eight columns are a run of them. A view
through a window that skips columns, at a rank other than the accumulator's, or starting before
its first column or running past its last is refused.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowSteppingTwo:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(16, 16), "f32"]):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "f32",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                    "rmem",
                ]
            )
            T.fill(acc, 1.0)
            even = T.tensor_view(
                T.ptr_of(acc[0:16, 0:16:2]),
                layout=((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)),
            )
            T.fill(even, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(16, 16), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class ViewOfLowerRank:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(16, 16), "f32"]):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "f32",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                    "rmem",
                ]
            )
            T.fill(acc, 1.0)
            left = T.tensor_view(
                T.ptr_of(acc[0:16, 0:8]),
                layout=((2, 8 @ _warp.lane, 4 @ _warp.warp, 2), (64, 8, 2, 1)),
                shape=(128,),
            )
            T.fill(left, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(16, 16), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class ViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(16, 16), "f32"]):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "f32",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                    "rmem",
                ]
            )
            T.fill(acc, 1.0)
            past = T.tensor_view(
                T.ptr_of(acc[0:16, 8:16]),
                layout=((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                shape=(16, 16),
            )
            T.fill(past, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(16, 16), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class ViewBeforeItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(16, 16), "f32"]):
        with Mesh(
            (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
        ) as _warp:
            acc = T.alloc_tensor(
                tensor_type=Tensor[
                    (16, 16),
                    "f32",
                    ((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                    "rmem",
                ]
            )
            T.fill(acc, 1.0)
            before = T.tensor_view(
                T.ptr_of(acc[0:16, -8:8]),
                layout=((2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2), (2, 16, 128, 4, 1)),
                shape=(16, 16),
            )
            T.fill(before, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(2, 8 @ _warp.lane, 2, 4 @ _warp.warp, 2))
            T.copy(acc, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(16, 16), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))
