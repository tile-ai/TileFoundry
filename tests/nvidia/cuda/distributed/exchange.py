# RUN: roundtrip %s:Exchange
# RUN: execute %s:Exchange %s:Reference --writes out,buf,flag --launches 20

"""Two cards swap a block four times inside one kernel.

Each round sends the block that the round before got, so a card that does not wait sends a
wrong one. ``flag`` counts the rounds for each CTA. No barrier is inside the kernel.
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
class Exchange:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/exchange.cuh")
    def exchange(
        x: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
        buf: Tensor[(2, 2, 64, 4), "f32", ((2 @ m.g, 2, 4 @ m.c, 16 @ m.t, 4), (S, 256, 64, 4, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        out: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        x: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
        buf: Tensor[(2, 2, 64, 4), "f32", ((2 @ m.g, 2, 4 @ m.c, 16 @ m.t, 4), (S, 256, 64, 4, 1))],
        flag: Tensor[(2, 4), "i64", ((2 @ m.g, 4 @ m.c), (F, 1))],
        out: Tensor[(2, 64, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ):
        launch(exchange, x, buf, flag, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(2, 64, 4), "f32"]):
        a = x[0:1, :, :]
        b = x[1:2, :, :]
        rounds = tf.concat([b + 2.0, a + 3.0, a + 2.0, b + 3.0], axis=0)
        return x + 4.0, tf.reshape(rounds, (2, 2, 64, 4)), tf.full_like(tf.zeros(Tensor[(2, 4), "i64"]), value=4)
