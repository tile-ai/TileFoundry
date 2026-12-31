# RUN: roundtrip %s:MatMulReduce
# RUN: execute %s:MatMulReduce %s:Reference --writes c,buf,flag --rtol 1e-5

"""A kernel multiplies the columns that two cards hold, then adds the products of the cards."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)
F = DimVar("F", 1, 2**40)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class MatMulReduce:
    m = Mesh(_TOPOLOGIES[:2], layout=(2, 4), names=("g", "c"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/matmul_reduce.cuh")
    def matmul_reduce(
        a: Tensor[(64, 32), "f32", ((4 @ m.c, 16, 2 @ m.g, 16), (256, 16, 0, 1))],
        b: Tensor[(32, 8), "f32", ((2 @ m.g, 16, 8), (0, 8, 1))],
        buf: Tensor[(2, 64, 8), "f32", ((2 @ m.g, 4 @ m.c, 16, 8), (S, 128, 8, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        c: Tensor[(64, 8), "f32", ((4 @ m.c, 16, 8), (128, 8, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(64, 32), "f32", ((4 @ m.c, 16, 2 @ m.g, 16), (256, 16, 0, 1))],
        b: Tensor[(32, 8), "f32", ((2 @ m.g, 16, 8), (0, 8, 1))],
        buf: Tensor[(2, 64, 8), "f32", ((2 @ m.g, 4 @ m.c, 16, 8), (S, 128, 8, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        c: Tensor[(64, 8), "f32", ((4 @ m.c, 16, 8), (128, 8, 1))],
    ):
        launch(matmul_reduce, a, b, buf, flag, c, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    """Each CTA halves its 16 rows. A card gets its own half, then the sum of the other half."""

    @func
    def run(a: Tensor[(64, 32), "f32"], b: Tensor[(32, 8), "f32"]):
        p = tf.reshape(a[:, 0:16] @ b[0:16, :], (4, 16, 8))
        q = tf.reshape(a[:, 16:32] @ b[16:32, :], (4, 16, 8))
        total = p + q
        first = tf.concat([q[:, 0:8, :], total[:, 8:16, :]], axis=1)
        second = tf.concat([total[:, 0:8, :], p[:, 8:16, :]], axis=1)
        buf = tf.reshape(tf.concat([first, second], axis=0), (2, 64, 8))
        return tf.reshape(total, (64, 8)), buf, tf.full_like(tf.zeros(Tensor[(2, 4), "i64"]), value=2)
