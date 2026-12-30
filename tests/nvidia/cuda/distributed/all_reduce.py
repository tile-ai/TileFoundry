# RUN: roundtrip %s:AllReduce
# RUN: execute %s:AllReduce %s:Reference --writes out,buf,flag

"""A kernel adds the tensors of two cards, and each card gets the sum.

Each card adds one half and sends it back. Each number is added once, so the result has the
same bits as the sum on one card.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)
F = DimVar("F", 1, 2**40)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class AllReduce:
    m = Mesh(_TOPOLOGIES[:2], layout=(2, 4), names=("g", "c"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/all_reduce.cuh")
    def all_reduce(
        x: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16, 4), (0, 64, 4, 1))],
        buf: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16, 4), (S, 64, 4, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        out: Tensor[(64, 4), "f32", ((4 @ m.c, 16, 4), (64, 4, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        x: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16, 4), (0, 64, 4, 1))],
        buf: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16, 4), (S, 64, 4, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        out: Tensor[(64, 4), "f32", ((4 @ m.c, 16, 4), (64, 4, 1))],
    ):
        launch(all_reduce, x, buf, flag, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    """Each CTA halves its 16 rows. A card gets its own half, then the sum of the other half."""

    @func
    def run(x: Tensor[(2, 64, 4), "f32"]):
        a = tf.reshape(x[0:1, :, :], (4, 16, 4))
        b = tf.reshape(x[1:2, :, :], (4, 16, 4))
        total = a + b
        first = tf.concat([b[:, 0:8, :], total[:, 8:16, :]], axis=1)
        second = tf.concat([total[:, 0:8, :], a[:, 8:16, :]], axis=1)
        buf = tf.reshape(tf.concat([first, second], axis=0), (2, 64, 4))
        return tf.reshape(total, (64, 4)), buf, tf.full_like(tf.zeros(Tensor[(2, 4), "i64"]), value=2)
