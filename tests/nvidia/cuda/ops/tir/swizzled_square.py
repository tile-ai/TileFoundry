# RUN: as_script %s:SwizzledSquare > %t.first.py
# RUN: as_script %t.first.py:SwizzledSquare > %t.second.py
# RUN: diff %t.first.py %t.second.py
# RUN: emit %t.first.py:SwizzledSquare | filecheck %s
# RUN: execute %t.first.py:SwizzledSquare %s:Reference --writes dst

# CHECK: cute::make_composed_layout(cute::Swizzle<2, 2, 2>{}, cute::Int<0>{}, cute::make_layout(cute::make_shape(cute::Int<128>{}, cute::Int<4>{}), cute::make_stride(cute::Int<4>{}, cute::Int<1>{})))

"""Square a (128, 4) f32 tile staged through XOR-swizzled shared memory."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_ROWS, _COLS = 128, 4
_SWIZZLE = Swizzle(2, 2, 2)


def _swizzled_rows(mesh: Mesh) -> ShardLayout:
    """The same rows, reached through the swizzle.

    ``Swizzle(2, 2, 2)`` XORs Y bits 4-5 onto Z bits 2-3, so over this
    (128, 4) f32 tile thread ``t`` holds the row ``t ^ ((t >> 2) & 3)``: the
    address really moves, and the four elements of a row stay together.
    """
    return ShardLayout(
        ComposedLayout(inner=_SWIZZLE, offset=0, outer=Layout((_ROWS, _COLS), (_COLS, 1))),
        (Split(0),),
        mesh,
    )


@module(entry="swizzled_square_host", target=_CUDA, topologies=(Topology("thread", _ROWS),))
class SwizzledSquare:
    """Square a tile that is staged through swizzled shared memory."""

    @prim_func(target=_CUDA)
    def swizzled_square_device(
        src: Tensor[(_ROWS, _COLS), "f32"],
        dst: Tensor[(_ROWS, _COLS), "f32"],
    ):
        with Mesh((Topology("thread", _ROWS),), Layout((_ROWS,), (1,)), ("t",)) as threads:
            src_view = T.tensor_view(T.ptr_of(src), layout=(_ROWS @ threads.t, _COLS))
            dst_view = T.tensor_view(T.ptr_of(dst), layout=(_ROWS @ threads.t, _COLS))
            tile = T.alloc_tensor(Tensor[(_ROWS, _COLS), "f32", _swizzled_rows(threads), "smem"])
            fragment = T.alloc_tensor(Tensor[(_ROWS, _COLS), "f32", ((_ROWS @ threads.t, _COLS), (_COLS, 1)), "rmem"])
            T.copy(src_view, tile)
            T.sync(threads)
            T.copy(tile, fragment)
            T.binary(fragment, fragment, fragment, kind=expr.BinaryKind.MUL)
            T.copy(fragment, dst_view)

    @prim_func(target=cpu.Target())
    def swizzled_square_host(
        src: Tensor[(_ROWS, _COLS), "f32"],
        dst: Tensor[(_ROWS, _COLS), "f32"],
    ):
        launch(
            swizzled_square_device,
            src,
            dst,
            grid=(1, 1, 1),
            block=(_ROWS, 1, 1),
        )


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(src: Tensor[(_ROWS, _COLS), "f32"]):
        return src * src
