# REQUIRES: sm89
# RUN: execute %s:SixRows %s:Reference --writes out
# RUN: execute %s:PartRow %s:PartRowReference --writes out

"""Rows of six floats staged into shared memory, whole and as part of a wider row."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="six_rows_host", target=_CUDA, topologies=(Topology("thread", 1),))
class SixRows:
    """Two rows run on as twelve floats, but a row of 24 bytes splits into words of 8, not 16."""

    @prim_func(target=_CUDA)
    def six_rows_device(a: Tensor[(2, 6), "f32"], out: Tensor[(2, 6), "f32"]):
        with Mesh((Topology("thread", 1),), layout=(1,), names=("t",)) as _thread:
            shared = T.alloc_tensor(Tensor[(2, 6), "f32", "smem"])
            rows = T.tensor_view(T.ptr_of(a), layout=((2, 6), (6, 1)))
            T.copy_async(rows, shared)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            out_view = T.tensor_view(T.ptr_of(out), layout=((2, 6), (6, 1)))
            T.copy(shared, out_view)

    @prim_func(target=cpu.Target())
    def six_rows_host(a: Tensor[(2, 6), "f32"], out: Tensor[(2, 6), "f32"]):
        launch(six_rows_device, a, out, grid=(1, 1, 1), block=(1, 1, 1))


@module(entry="part_row_host", target=_CUDA, topologies=(Topology("thread", 1),))
class PartRow:
    """Six floats land at the start of a row of eight, and the rest of the tile keeps its guard."""

    @prim_func(target=_CUDA)
    def part_row_device(a: Tensor[(1, 6), "f32"], guard: Tensor[(2, 8), "f32"], out: Tensor[(2, 8), "f32"]):
        with Mesh((Topology("thread", 1),), layout=(1,), names=("t",)) as _thread:
            tile = T.alloc_tensor(Tensor[(2, 8), "f32", "smem"])
            guard_view = T.tensor_view(T.ptr_of(guard), layout=((2, 8), (8, 1)))
            T.copy(guard_view, tile)
            row = T.tensor_view(T.ptr_of(a), layout=((1, 6), (6, 1)))
            start = T.tensor_view(T.ptr_of(tile[0:1, 0:6]), layout=((1, 6), (8, 1)))
            T.copy_async(row, start)
            T.cp_async_commit()
            T.cp_async_wait(n=0)
            out_view = T.tensor_view(T.ptr_of(out), layout=((2, 8), (8, 1)))
            T.copy(tile, out_view)

    @prim_func(target=cpu.Target())
    def part_row_host(a: Tensor[(1, 6), "f32"], guard: Tensor[(2, 8), "f32"], out: Tensor[(2, 8), "f32"]):
        launch(part_row_device, a, guard, out, grid=(1, 1, 1), block=(1, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(2, 6), "f32"]):
        return a


@module(entry="run", target=cpu.Target())
class PartRowReference:
    @func
    def run(a: Tensor[(1, 6), "f32"], guard: Tensor[(2, 8), "f32"]):
        return tf.insert_slice(guard, a, (0, 0))
