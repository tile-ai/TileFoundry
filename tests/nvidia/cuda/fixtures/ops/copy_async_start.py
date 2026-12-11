"""Parameters ``copy_async`` reads into a shared tile, one row of ``a`` per thread, then copies out.

``RowsAsync`` reads rows of four floats in words of 16 bytes and ``PairsAsync``
rows of two in words of 8. ``ColumnsFromOne`` reads columns 1 to 4 of rows of
eight, so the copy starts 4 bytes past the parameter's pointer.
``ColumnsEachRound`` reads columns ``k + 1`` to ``k + 4`` of rows of twelve in
rounds ``k`` of 0 and 4, so each copy starts 4 bytes past a multiple of 16.
``RowsInSecondCta``, ``RowsInFirstHalf`` and ``RowsInSecondHalf`` copy in a
slice of the CTAs or threads.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_LENGTH = DimVar("length", 1, 8)


def _rows(mesh, columns, stride=None, rows=128):
    layout = types.Layout((rows, columns), (stride or columns, 1))
    return types.ShardLayout(layout, (types.Split(0),), mesh)


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsAsync:
    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
            T.copy_async(src, staged)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class PairsAsync:
    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 2), "f32"], b: Tensor[(128, 2), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 2), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 2))
            src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 2))
            T.copy_async(src, staged)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 2))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 2), "f32"], b: Tensor[(128, 2), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class ColumnsFromOne:
    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 8), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            src = T.tensor_view(T.ptr_of(a[0:128, 1:5]), layout=_rows(m, 4, 8))
            T.copy_async(src, staged)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 8), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsInNoRound:
    """``RowsAsync`` with its copy in a loop of no rounds."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            for _ in range(0):
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsInLoopBelowIntMin:
    """``RowsInNoRound`` in one round below the least ``int``, which an ``int64_t`` index holds."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            for _ in range(-2147483649, -2147483648):
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsInLoopFromIntMin:
    """``RowsInNoRound`` in one round from the least ``int``, which holds both bounds."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            for _ in range(-2147483648, -2147483647):
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsAfterReturn:
    """``RowsAsync`` after a ``return`` every launch takes, so nothing after it runs."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            if 0 < 1:
                return
            src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
            T.copy_async(src, staged)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class ColumnsWhenLong:
    """Columns 0 to 3 of rows of eight, then columns 1 to 4 when ``n`` is long.

    The second copy is in a loop that runs once when ``n`` holds more than four
    elements and not at all otherwise. A TIR ``if`` cannot test the length, since
    its condition is a name or a constant and a name bound to a length does not
    reach CUDA code.
    """

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 8), "f32"], n: Tensor[(_LENGTH,), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            src = T.tensor_view(T.ptr_of(a[0:128, 0:4]), layout=_rows(m, 4, 8))
            T.copy_async(src, staged)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            for _ in range(4, shape_of(n, axis=0), 8):
                shifted = T.tensor_view(T.ptr_of(a[0:128, 1:5]), layout=_rows(m, 4, 8))
                T.copy_async(shifted, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
            T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 8), "f32"], n: Tensor[(_LENGTH,), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, n, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class GatherRows:
    """The rows of ``a`` that ``idx`` names, without a fill."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            table = T.tensor_view(T.ptr_of(a), layout=(128, 4), shape=(128, 4))
            rows = T.tensor_view(T.ptr_of(tile), layout=(128, 4), shape=(128, 4))
            index = T.tensor_view(T.ptr_of(idx), layout=(128,), shape=(128,))
            T.copy_async(table, rows, index)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, idx, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class GatherRowsOrZero:
    """``GatherRows`` with a fill of 0."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            table = T.tensor_view(T.ptr_of(a), layout=(128, 4), shape=(128, 4))
            rows = T.tensor_view(T.ptr_of(tile), layout=(128, 4), shape=(128, 4))
            index = T.tensor_view(T.ptr_of(idx), layout=(128,), shape=(128,))
            T.copy_async(table, rows, index, fill=0)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, idx, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class GatherRowsOrFill:
    """``GatherRows`` with a fill of 2.5."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            table = T.tensor_view(T.ptr_of(a), layout=(128, 4), shape=(128, 4))
            rows = T.tensor_view(T.ptr_of(tile), layout=(128, 4), shape=(128, 4))
            index = T.tensor_view(T.ptr_of(idx), layout=(128,), shape=(128,))
            T.copy_async(table, rows, index, fill=2.5)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            T.sync(m)
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], idx: Tensor[(128,), "i64"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, idx, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class ColumnsEachRound:
    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 12), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
            staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
            for k in range(0, 8, 4):
                src = T.tensor_view(T.ptr_of(a[0:128, k + 1 : k + 5]), layout=_rows(m, 4, 12))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
                T.sync(m)
            dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
            T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 12), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("cta", 2), Topology("thread", 128)))
class RowsInSecondCta:
    """``RowsAsync`` in CTA 1 alone."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        with Mesh((Topology("cta", 2),), Layout(shape=(2,), strides=(1,)), ("c",)) as ctas:
            with ctas[1:2] as second:
                with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
                    tile = T.alloc_tensor(Tensor[(128, 4), "f32", "smem"])
                    staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4))
                    src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
                    T.copy_async(src, staged)
                    T.cp_async_commit()
                    T.cp_async_wait(n=0)
                    T.sync(m)
                    dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
                    T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
        launch(device, a, b, grid=(2, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsInFirstHalf:
    """Rows of four floats, one per thread of threads 0 to 63."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(64, 4), "f32"], b: Tensor[(64, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as threads:
            with threads[0:64] as m:
                tile = T.alloc_tensor(Tensor[(64, 4), "f32", "smem"])
                staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4, rows=64))
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4, rows=64))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
                T.sync(m)
                dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4, rows=64))
                T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(64, 4), "f32"], b: Tensor[(64, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="host", target=_CUDA, topologies=(Topology("thread", 128),))
class RowsInSecondHalf:
    """``RowsInFirstHalf`` in threads 64 to 127."""

    @prim_func(target=_CUDA)
    def device(a: Tensor[(64, 4), "f32"], b: Tensor[(64, 4), "f32"]):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as threads:
            with threads[64:128] as m:
                tile = T.alloc_tensor(Tensor[(64, 4), "f32", "smem"])
                staged = T.tensor_view(T.ptr_of(tile), layout=_rows(m, 4, rows=64))
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4, rows=64))
                T.copy_async(src, staged)
                T.cp_async_commit()
                T.cp_async_wait(n=0)
                T.sync(m)
                dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4, rows=64))
                T.copy(staged, dst)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(64, 4), "f32"], b: Tensor[(64, 4), "f32"]):
        launch(device, a, b, grid=(1, 1, 1), block=(128, 1, 1))
