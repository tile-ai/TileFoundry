# RUN: roundtrip %s:AxisBroadcast
# RUN: execute %s:AxisBroadcast %s:Reference --writes rows,volumes
# RUN: not build %s:ShardBroadcast 2>&1 | filecheck %s
# CHECK: {{^}}ValueError: {{.*}}CUDA pointwise rhs axis 1 has a different local extent or split

"""Both sides of a noncommutative binary operation broadcast by axis."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import expr
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")
THREAD = Topology("thread", 1)


@module(entry="run", target=CUDA, topologies=(THREAD,))
class AxisBroadcast:
    @prim_func(target=CUDA)
    def device(
        a: Tensor[(4, 8), "f32"],
        b: Tensor[(2, 3, 4), "f32"],
        row: Tensor[(1, 8), "f32"],
        tail: Tensor[(4,), "f32"],
        column: Tensor[(3, 1), "f32"],
        plane: Tensor[(1, 3, 4), "f32"],
        middle: Tensor[(2, 1, 4), "f32"],
        rows: Tensor[(2, 4, 8), "f32"],
        volumes: Tensor[(4, 2, 3, 4), "f32"],
    ):
        with Mesh((THREAD,), layout=(1,), names=("lane",)):
            tile2 = T.alloc_tensor(Tensor[(4, 8), "f32", "rmem"])
            tile3 = T.alloc_tensor(Tensor[(2, 3, 4), "f32", "rmem"])
            result2 = T.alloc_tensor(Tensor[(4, 8), "f32", "rmem"])
            result3 = T.alloc_tensor(Tensor[(2, 3, 4), "f32", "rmem"])
            T.copy(a, tile2)
            T.copy(b, tile3)

            row_reg = T.alloc_tensor(Tensor[(1, 8), "f32", "rmem"])
            T.copy(row, row_reg)
            T.binary(tile2, row_reg, result2, kind=expr.BinaryKind.SUB)
            out_rows_0 = T.tensor_view(T.ptr_of(rows[0:1, :, :]), shape=(4, 8), layout=(4, 8))
            T.copy(result2, out_rows_0)
            T.binary(row_reg, tile2, result2, kind=expr.BinaryKind.SUB)
            out_rows_1 = T.tensor_view(T.ptr_of(rows[1:2, :, :]), shape=(4, 8), layout=(4, 8))
            T.copy(result2, out_rows_1)

            tail_reg = T.alloc_tensor(Tensor[(4,), "f32", "rmem"])
            T.copy(tail, tail_reg)
            T.binary(tail_reg, tile3, result3, kind=expr.BinaryKind.SUB)
            out_tail = T.tensor_view(T.ptr_of(volumes[0:1, :, :, :]), shape=(2, 3, 4), layout=(2, 3, 4))
            T.copy(result3, out_tail)

            column_reg = T.alloc_tensor(Tensor[(3, 1), "f32", "rmem"])
            T.copy(column, column_reg)
            T.binary(tile3, column_reg, result3, kind=expr.BinaryKind.SUB)
            out_column = T.tensor_view(T.ptr_of(volumes[1:2, :, :, :]), shape=(2, 3, 4), layout=(2, 3, 4))
            T.copy(result3, out_column)

            plane_reg = T.alloc_tensor(Tensor[(1, 3, 4), "f32", "rmem"])
            T.copy(plane, plane_reg)
            T.binary(plane_reg, tile3, result3, kind=expr.BinaryKind.SUB)
            out_plane = T.tensor_view(T.ptr_of(volumes[2:3, :, :, :]), shape=(2, 3, 4), layout=(2, 3, 4))
            T.copy(result3, out_plane)

            middle_reg = T.alloc_tensor(Tensor[(2, 1, 4), "f32", "rmem"])
            T.copy(middle, middle_reg)
            T.binary(tile3, middle_reg, result3, kind=expr.BinaryKind.SUB)
            out_middle = T.tensor_view(T.ptr_of(volumes[3:4, :, :, :]), shape=(2, 3, 4), layout=(2, 3, 4))
            T.copy(result3, out_middle)

    @prim_func(target=cpu.Target())
    def run(
        a: Tensor[(4, 8), "f32"],
        b: Tensor[(2, 3, 4), "f32"],
        row: Tensor[(1, 8), "f32"],
        tail: Tensor[(4,), "f32"],
        column: Tensor[(3, 1), "f32"],
        plane: Tensor[(1, 3, 4), "f32"],
        middle: Tensor[(2, 1, 4), "f32"],
        rows: Tensor[(2, 4, 8), "f32"],
        volumes: Tensor[(4, 2, 3, 4), "f32"],
    ):
        launch(device, a, b, row, tail, column, plane, middle, rows, volumes, grid=(1, 1, 1), block=(1, 1, 1))


THREAD_GRID = Topology("thread", 4)


@module(entry="run", target=CUDA, topologies=(THREAD_GRID,))
class ShardBroadcast:
    @prim_func(target=CUDA)
    def device():
        with Mesh((THREAD_GRID,), Layout((2, 2), (2, 1)), names=("x", "y")) as m:
            tile = T.alloc_tensor(Tensor[(2, 4), "f32", (2, 4 @ m.x), "rmem"])
            row = T.alloc_tensor(Tensor[(1, 4), "f32", (1, 4 @ m.y), "rmem"])
            T.binary(tile, row, tile, kind=expr.BinaryKind.SUB)

    @prim_func(target=cpu.Target())
    def run():
        launch(device, grid=(1, 1, 1), block=(4, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        a: Tensor[(4, 8), "f32"],
        b: Tensor[(2, 3, 4), "f32"],
        row: Tensor[(1, 8), "f32"],
        tail: Tensor[(4,), "f32"],
        column: Tensor[(3, 1), "f32"],
        plane: Tensor[(1, 3, 4), "f32"],
        middle: Tensor[(2, 1, 4), "f32"],
    ):
        rows = tf.stack((a - row, row - a), axis=0)
        volumes = tf.stack((tail - b, b - column, plane - b, b - middle), axis=0)
        return rows, volumes
