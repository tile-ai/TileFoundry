"""Hand-written TIR kernels that view registers through another view of a window of them.

Each lane holds row ``r`` of ``held`` in register ``r``. Two kernels zero row 3 as row 0 of a
view from row 3, one through a bound pointer, one picked from a tuple in a tuple. A view over
another view starts where that view does. One past the base or numbering its registers apart
from it is refused whether that view is inline, bound, behind a bound pointer or in a tuple,
and over each element a run-time index may pick. A window of a bound view lies in that view.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class RowThroughBoundPointer:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            middle = T.tensor_view(T.ptr_of(held[3:7, :]), layout=((4, 32 @ _warp.lane), (32, 1)))
            first = T.ptr_of(middle)
            row = T.tensor_view(first, layout=((1, 32 @ _warp.lane), (32, 1)), shape=(1, 32))
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class InlineViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            rows = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
                ),
                layout=((4, 32 @ _warp.lane), (32, 1)),
                shape=(4, 32),
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class InlineViewNumberedApart:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(4, 4, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[
                    (4, 4, 32), "f32", ((4, 4, 32 @ _warp.lane), (128, 32, 1)), "rmem"
                ]
            )
            T.fill(held, 1.0)
            rows = T.tensor_view(
                T.ptr_of(
                    T.tensor_view(
                        T.ptr_of(held[1:3, :, :]),
                        layout=((2, 4, 32 @ _warp.lane), (128, 32, 1)),
                    )
                ),
                layout=((2, 2, 32 @ _warp.lane), (64, 32, 1)),
                shape=(2, 2, 32),
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(4, 4, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(4, 4, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class BoundViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            rows = T.tensor_view(
                T.ptr_of(last), layout=((4, 32 @ _warp.lane), (32, 1)), shape=(4, 32)
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class BoundViewNumberedApart:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(4, 4, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[
                    (4, 4, 32), "f32", ((4, 4, 32 @ _warp.lane), (128, 32, 1)), "rmem"
                ]
            )
            T.fill(held, 1.0)
            middle = T.tensor_view(
                T.ptr_of(held[1:3, :, :]), layout=((2, 4, 32 @ _warp.lane), (128, 32, 1))
            )
            rows = T.tensor_view(
                T.ptr_of(middle), layout=((2, 2, 32 @ _warp.lane), (64, 32, 1)), shape=(2, 2, 32)
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(4, 4, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(4, 4, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class BoundPointerPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            first = T.ptr_of(last)
            rows = T.tensor_view(first, layout=((4, 32 @ _warp.lane), (32, 1)), shape=(4, 32))
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class TupleViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            pair = (last, last)
            chosen = pair[1]
            rows = T.tensor_view(
                T.ptr_of(chosen), layout=((4, 32 @ _warp.lane), (32, 1)), shape=(4, 32)
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class TupleAtRunTimePastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            first = T.tensor_view(T.ptr_of(held[0:2, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            pair = (first, last)
            for i in range(2):
                chosen = pair[i]
                rows = T.tensor_view(
                    T.ptr_of(chosen), layout=((4, 32 @ _warp.lane), (32, 1)), shape=(4, 32)
                )
                T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class RowThroughNestedTuple:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            low = T.tensor_view(T.ptr_of(held[3:5, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            last = T.tensor_view(T.ptr_of(held[6:8, :]), layout=((2, 32 @ _warp.lane), (32, 1)))
            pair = (low, last)
            pairs = (pair, pair)
            inner = pairs[1]
            chosen = inner[0]
            rows = T.tensor_view(
                T.ptr_of(chosen), layout=((3, 32 @ _warp.lane), (32, 1)), shape=(3, 32)
            )
            row = T.tensor_view(
                T.ptr_of(rows), layout=((1, 32 @ _warp.lane), (32, 1)), shape=(1, 32)
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class WindowOfBoundViewPastItsBase:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            middle = T.tensor_view(T.ptr_of(held[2:6, :]), layout=((4, 32 @ _warp.lane), (32, 1)))
            rows = T.tensor_view(
                T.ptr_of(middle[2:4, :]), layout=((3, 32 @ _warp.lane), (32, 1)), shape=(3, 32)
            )
            T.fill(rows, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))
