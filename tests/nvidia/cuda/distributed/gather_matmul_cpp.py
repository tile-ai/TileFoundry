# RUN: roundtrip %s:GatherMatMul
# RUN: execute %s:GatherMatMul %s:Reference --writes c,buf,flag --rtol 1e-5

"""A kernel multiplies the rows that two cards hold, and each card gets the full product.

The rows of the other card come in blocks, and the kernel computes a block when it is there.
``buf`` holds the part of the other card only, so no card stores all of ``a``.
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
class GatherMatMul:
    m = Mesh(_TOPOLOGIES[:2], layout=(2, 4), names=("g", "c"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/gather_matmul.cuh")
    def gather_matmul(
        a: Tensor[(128, 32), "f32", ((2 @ m.g, 4 @ m.c, 16, 32), (0, 512, 32, 1))],
        b: Tensor[(32, 8), "f32"],
        buf: Tensor[(128, 32), "f32", ((2 @ m.g, 4 @ m.c, 16, 32), (S, 512, 32, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        c: Tensor[(128, 8), "f32", ((2, 4 @ m.c, 16, 8), (512, 128, 8, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(128, 32), "f32", ((2 @ m.g, 4 @ m.c, 16, 32), (0, 512, 32, 1))],
        b: Tensor[(32, 8), "f32"],
        buf: Tensor[(128, 32), "f32", ((2 @ m.g, 4 @ m.c, 16, 32), (S, 512, 32, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        c: Tensor[(128, 8), "f32", ((2, 4 @ m.c, 16, 8), (512, 128, 8, 1))],
    ):
        launch(gather_matmul, a, b, buf, flag, c, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(128, 32), "f32"], b: Tensor[(32, 8), "f32"]):
        buf = tf.concat([a[64:128, :], a[0:64, :]], axis=0)
        return a @ b, buf, tf.full_like(tf.zeros(Tensor[(2, 4), "i64"]), value=2)
