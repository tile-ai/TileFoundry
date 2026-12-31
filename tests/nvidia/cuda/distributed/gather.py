# RUN: roundtrip %s:Gather
# RUN: tilefoundry schedule finalize %s:Gather %t.py
# RUN: execute %t.py:Gather %s:Reference --writes out

"""An all-gather in HIR: each CTA copies its rows of the part of each card.

``S`` is the distance between the parts of two cards, in elements. The ``Reshard`` that joins
the parts moves no data, and the kernel runs from the program that ``finalize`` prints.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

S = DimVar("S", 1, 2**40)


@module(
    entry="gather",
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16)),
)
class Gather:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gather(x: Tensor[(128, 64), "f32", ((2 @ m.g, 64, 64), (S, 64, 1))]) -> Tensor[(128, 64), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(4,), names=("c",)) as ctas:
                with Mesh(("thread",), layout=(16,), names=("t",)) as threads:
                    out = tf.empty(Tensor[(128, 64), "f32"])
                    whole = tf.reshard(x, ((2, 64, 64), (S, 64, 1)), "gmem")
                    for u in range(2):
                        row = 64 * u + 16 * ctas.c
                        tile = tf.empty(Tensor[(16, 64), "f32", (16 @ threads.t, 64) @ {ctas.c @ V()}, "rmem"])
                        rows = tf.schedule((whole[row:row + 16, :], tile), op=T.copy())
                        out = tf.insert_slice(out, rows, (row, 0))
                    return out


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(128, 64), "f32"]):
        return x
