"""Hand-written TIR kernels that reach registers through a window or view inline in another.

Each lane holds row ``r`` of ``held`` in register ``r``. ``RowThroughTwoWindows`` zeroes row 3
as row 1 of rows 2 to 5, and ``RowThroughWindowedView`` as row 1 of a view of them. Inline
under another, a window stepping 2, a view past its base, a view numbering its registers
apart from its base and a plain view of registers are refused, as each would be if bound.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class RowThroughTwoWindows:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(held[2:6, :][1:2, :]), layout=((1, 32 @ _warp.lane), (32, 1))
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class RowThroughWindowedView:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(
                        T.ptr_of(held[2:6, :]), layout=((4, 32 @ _warp.lane), (32, 1))
                    )[1:2, :]
                ),
                layout=((1, 32 @ _warp.lane), (32, 1)),
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfSteppingWindow:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(held[1:7:2, :][1:2, :]), layout=((1, 32 @ _warp.lane), (32, 1))
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfViewOverSteppingWindow:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(
                        T.ptr_of(held[1:7:2, :]), layout=((3, 32 @ _warp.lane), (32, 1))
                    )[1:2, :]
                ),
                layout=((1, 32 @ _warp.lane), (32, 1)),
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(
                        T.ptr_of(held[6:8, :]),
                        layout=((4, 32 @ _warp.lane), (32, 1)),
                        shape=(4, 32),
                    )[3:4, :]
                ),
                layout=((1, 32 @ _warp.lane), (32, 1)),
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfViewNumberedApart:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(4, 4, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[
                    (4, 4, 32), "f32", ((4, 4, 32 @ _warp.lane), (128, 32, 1)), "rmem"
                ]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(
                        T.ptr_of(held[1:3, 1:3, :]),
                        layout=((2, 2, 32 @ _warp.lane), (64, 32, 1)),
                    )[1:2, :, :]
                ),
                layout=((1, 2, 32 @ _warp.lane), (64, 32, 1)),
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(4, 4, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(4, 4, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfPlainView:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(T.tensor_view(T.ptr_of(held[2:5, :]), layout=(3, 32))[1:2, :]),
                layout=((1, 32 @ _warp.lane), (32, 1)),
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))
