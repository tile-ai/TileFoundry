"""A CTA-placed register value consumed by a finer thread scope."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(
    entry="run",
    target=cpu.Target(),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class CoarseRmem:
    mesh = Mesh(("cta",), (2,), names=("block",))

    @func
    def run(x: Tensor[(8 @ mesh.block,), "f32", "rmem"]):
        with mesh:
            with Mesh(("thread",), (4,), names=("lane",)) as _lanes:
                return tf.add(x, x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: input 0 is laid out more coarsely and kept in rmem, which does not reach the units this runs on; reshard it to smem or gmem first
# CHECK: at {{.*}}/coarse_rmem.py:[[# @LINE - 4]]:24
