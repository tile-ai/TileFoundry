"""A thread-placed value that only a reshard carries into a CTA scope."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(
    entry="run",
    target=cpu.Target(),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class ReshardEscape:
    @func
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (4,), names=("lane",)) as lanes:
            value = tf.reshard(x, (8 @ lanes.lane,), "rmem")
        with Mesh(("cta",), (2,), names=("block",)) as blocks:
            return tf.reshard(value, (8 @ blocks.block,), "smem")

# RUN: roundtrip %s:ReshardEscape | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 2), Topology("thread", 4),))
# CHECK: class ReshardEscape:
# CHECK: cta = Mesh(("cta",), layout=(2,), names=("block",))
# CHECK: @func
# CHECK: def run(
# CHECK: x: Tensor[(8,), "f32"]
# CHECK: ) -> Tensor[(8,), "f32", (2 @ cta.block, 4), "smem"]:
# CHECK: with Mesh(("thread",), layout=(4,), names=("lane",)) as thread:
# CHECK: value = tf.reshard(x, layout=(4 @ thread.lane, 2), storage="rmem")
# CHECK: with cta:
# CHECK: v2 = tf.reshard(value, layout=(2 @ cta.block, 4), storage="smem")
# CHECK: return v2
