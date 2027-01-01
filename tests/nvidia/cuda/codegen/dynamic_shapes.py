# RUN: roundtrip %s:DynamicShapes
# RUN: execute %s:DynamicShapes %s:Reference --writes product,sums,normal,staged,squares --rtol 1e-4 --atol 1e-4 --dim M=1 --dim N=1 --dim K=1
# RUN: execute %s:DynamicShapes %s:Reference --writes product,sums,normal,staged,squares --rtol 1e-4 --atol 1e-4 --dim M=7 --dim N=33 --dim K=40
# RUN: execute %s:DynamicShapes %s:Reference --writes product,sums,normal,staged,squares --rtol 1e-4 --atol 1e-4 --dim M=64 --dim N=100 --dim K=128

"""One compiled module runs hand-written kernels at several shapes, loop counts and CTA counts."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
M = DimVar("M", 1, 64)
N = DimVar("N", 1, 100)
K = DimVar("K", 1, 128)
_WARP = Topology("thread", 32)
_TILES = Topology("cta", ceildiv(N, 4))


@module(entry="host", target=_CUDA)
class DynamicShapes:
    @prim_func(target=_CUDA)
    def matmul(a: Tensor[(M, K), "f32"], b: Tensor[(K, N), "f32"], c: Tensor[(M, N), "f32"]):
        """One CTA per row of the result; each lane owns a column and loops over K."""
        with Mesh((Topology("cta", M),), layout=(M,), names=("row",)) as cta:
            with Mesh((_WARP,), layout=(32,), names=("lane",)) as warp:
                m = cta.row
                lhs = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
                rhs = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
                acc = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
                for start in range(0, shape_of(c, axis=1), 32):
                    n = start + warp.lane
                    if n < shape_of(c, axis=1):
                        T.fill(acc, 0.0)
                        for k in range(0, shape_of(a, axis=1)):
                            view_1 = T.tensor_view(T.ptr_of(a[m:m + 1, k:k + 1]), layout=(1, 1), shape=(1, 1))
                            T.copy(view_1, lhs)
                            view_2 = T.tensor_view(T.ptr_of(b[k:k + 1, n:n + 1]), layout=(1, 1), shape=(1, 1))
                            T.copy(view_2, rhs)
                            T.binary(lhs, rhs, lhs, kind=BinaryKind.MUL)
                            T.binary(acc, lhs, acc, kind=BinaryKind.ADD)
                        view_3 = T.tensor_view(T.ptr_of(c[m:m + 1, n:n + 1]), layout=(1, 1), shape=(1, 1))
                        T.copy(acc, view_3)


    @prim_func(target=_CUDA)
    def normalize_rows(x: Tensor[(M, N), "f32"], sums: Tensor[(M,), "f32"], out: Tensor[(M, N), "f32"]):
        """Each lane sums every 32nd element, the warp adds the parts, and a second loop divides."""
        with Mesh((Topology("cta", M), _WARP), layout=Layout((M, 32), (32, 1)), names=("row", "lane")) as units:
            m = units.row
            part = T.alloc_tensor(tensor_type=Tensor[(32, 1), "f32", (32 @ units.lane, 1), "rmem"])
            total = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", ShardLayout(Layout((1,), (1,)), (B(), B()), units), "rmem"])
            value = T.alloc_tensor(tensor_type=Tensor[(1,), "f32", ShardLayout(Layout((1,), (1,)), (B(), B()), units), "rmem"])
            term = T.alloc_tensor(tensor_type=Tensor[(1, 1), "f32", "rmem"])
            T.fill(part, 0.0)
            for i in range(0, ceildiv(shape_of(x, axis=1), 32)):
                n = 32 * i + units.lane
                if n < shape_of(x, axis=1):
                    view_4 = T.tensor_view(T.ptr_of(x[m:m + 1, n:n + 1]), layout=(1, 1), shape=(1, 1))
                    T.copy(view_4, term)
                    T.binary(part, term, part, kind=BinaryKind.ADD)
            row_sum = T.tensor_view(T.ptr_of(sums[m:m + 1]), layout=ShardLayout(Layout((1,), (1,)), (B(), B()), units), shape=(1,))
            T.reduce(part, row_sum, axes=(1,), keepdim=False, kind=ReduceKind.SUM)
            with Mesh((_WARP,), layout=(32,)) as warp:
                T.sync(warp)
            T.copy(row_sum, total)
            for i in range(0, ceildiv(shape_of(x, axis=1), 32)):
                n = 32 * i + units.lane
                if n < shape_of(x, axis=1):
                    view_5 = T.tensor_view(T.ptr_of(x[m:m + 1, n:n + 1]), layout=(1,), shape=(1,))
                    T.copy(view_5, value)
                    T.binary(value, total, value, kind=BinaryKind.DIV)
                    view_6 = T.tensor_view(T.ptr_of(out[m:m + 1, n:n + 1]), layout=(1,), shape=(1,))
                    T.copy(value, view_6)


    @prim_func(target=_CUDA)
    def staged_tiles(x: Tensor[(N, 64), "f32"], out: Tensor[(N, 64), "f32"]):
        """Four rows per CTA, the last CTA fewer, staged through a ring of two shared buffers."""
        with Mesh((_TILES,), layout=(ceildiv(N, 4),), names=("tile",)) as cta:
            with Mesh((_WARP,), layout=(32,), names=("lane",)) as warp:
                ring_0 = T.tensor_view(0, dtype="f32", storage="smem", layout=(1, 64), shape=(1, 64))
                ring_1 = T.tensor_view(256, dtype="f32", storage="smem", layout=(1, 64), shape=(1, 64))
                ring = (ring_0, ring_1)
                for i in range(4):
                    row = 4 * cta.tile + i
                    if row < shape_of(x, axis=0):
                        stage = ring[i % 2]
                        view_7 = T.tensor_view(T.ptr_of(x[row:row + 1, :]), layout=(1, 64), shape=(1, 64))
                        T.copy_async(view_7, stage)
                        T.cp_async_commit()
                        T.cp_async_wait(n=0)
                        T.sync(warp)
                        view_8 = T.tensor_view(T.ptr_of(out[row:row + 1, :]), layout=(1, 64), shape=(1, 64))
                        T.copy(stage, view_8)
                        T.sync(warp)


    @prim_func(target=_CUDA)
    def split_rows(x: Tensor[(3 * M, 64), "f32"], out: Tensor[(3 * M, 64), "f32"], n: Tensor[(M,), "f32"]):
        """A layout splits 3 * M rows over M CTAs; each lane squares its part of three rows."""
        with Mesh((Topology("cta", M), _WARP), layout=Layout((M, 32), (32, 1)), names=("row", "lane")) as units:
            source = T.tensor_view(T.ptr_of(x), layout=ShardLayout(Layout((3 * M, 64), (64, 1)), (S(0), S(1)), units))
            target = T.tensor_view(T.ptr_of(out), layout=ShardLayout(Layout((3 * M, 64), (64, 1)), (S(0), S(1)), units))
            held = T.alloc_tensor(tensor_type=Tensor[(3 * M, 64), "f32", ShardLayout(Layout((M, 3, 32, 2), (192, 64, 2, 1)), (S(0), S(2)), units), "rmem"])
            T.copy(source, held)
            T.binary(held, held, held, kind=BinaryKind.MUL)
            T.copy(held, target)

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(M, K), "f32"], b: Tensor[(K, N), "f32"], product: Tensor[(M, N), "f32"],
        x: Tensor[(M, N), "f32"], sums: Tensor[(M,), "f32"], normal: Tensor[(M, N), "f32"],
        rows: Tensor[(N, 64), "f32"], staged: Tensor[(N, 64), "f32"],
        parts: Tensor[(3 * M, 64), "f32"], squares: Tensor[(3 * M, 64), "f32"],
    ):
        launch(matmul, a, b, product, grid=(shape_of(a, axis=0), 1, 1), block=(32, 1, 1))
        launch(normalize_rows, x, sums, normal, grid=(shape_of(x, axis=0), 1, 1), block=(32, 1, 1))
        launch(staged_tiles, rows, staged, grid=(ceildiv(shape_of(rows, axis=0), 4), 1, 1), block=(32, 1, 1), dynamic_smem=512)
        launch(split_rows, parts, squares, sums, grid=(shape_of(sums, axis=0), 1, 1), block=(32, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        a: Tensor[(M, K), "f32"], b: Tensor[(K, N), "f32"], x: Tensor[(M, N), "f32"],
        rows: Tensor[(N, 64), "f32"], parts: Tensor[(3 * M, 64), "f32"],
    ):
        sums = tf.reduce(x, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
        return tf.matmul(a, b), tf.reduce(x, axes=(1,), keepdim=False, kind=ReduceKind.SUM), x / sums, rows, parts * parts
