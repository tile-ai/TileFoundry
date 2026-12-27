"""A sibling region captures an earlier region value through its args edge."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(
    entry="run",
    target=cpu.Target(),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class RegionRebind:
    @func
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (4,), names=("t",)) as m:
            r = tf.reshard(x, (8 @ m.t,), "rmem")
            v2 = tf.reshard(r * 2.0, (8,), "gmem")
        with Mesh(("cta",), (2,), names=("c",)) as _c:
            t = v2
        return t

# RUN: roundtrip %s:RegionRebind | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 2), Topology("thread", 4),))
# CHECK: class RegionRebind:
# CHECK: @func
# CHECK: def run(
# CHECK: x: Tensor[(8,), "f32"]
# CHECK: ) -> Tensor[(8,), "f32"]:
# CHECK: with Mesh(("thread",), layout=(4,), names=("t",)) as thread:
# CHECK: r = tf.reshard(x, layout=(4 @ thread.t, 2), storage="rmem")
# CHECK: v1 = 2.0
# CHECK: v2_2 = tf.mul(r, v1)
# CHECK: v2 = tf.reshard(v2_2, layout=(8,), storage="gmem")
# CHECK: with Mesh(("cta",), layout=(2,), names=("c",)) as cta:
# CHECK: return v2
