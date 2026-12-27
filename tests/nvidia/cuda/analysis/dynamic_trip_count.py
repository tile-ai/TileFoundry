"""A loop whose trip count the program computes, used to exercise its refusal."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

CTAS = 132
N = CTAS * 128


@module(
    entry="kernel",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS),),
)
class DynamicTripCount:
    @func
    def kernel(x: Tensor[(N,), "f32"], reps: Tensor[(), "i64"]) -> Tensor[(N,), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as m:
            placed = tf.reshard(x, (N @ m.block,), "gmem")
            acc = placed
            bound = reps + 0
            for _step in range(bound):
                acc = tf.square(acc)
            return tf.reshard(acc, (N @ m.block,), "gmem")

# RUN: roundtrip %s:DynamicTripCount | filecheck %s
# CHECK: @module(entry="kernel", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
# CHECK: class DynamicTripCount:
# CHECK: cta = Mesh(("cta",), layout=(132,), names=("block",))
# CHECK: @func
# CHECK: def kernel(
# CHECK: x: Tensor[(16896,), "f32"],
# CHECK: reps: Tensor[(), "i64"]
# CHECK: ) -> Tensor[(16896,), "f32", (132 @ cta.block, 128)]:
# CHECK: with cta:
# CHECK: acc = tf.reshard(x, layout=(132 @ cta.block, 128), storage="gmem")
# CHECK: for _step in range(reps):
# CHECK: acc_2 = tf.square(acc)
# CHECK: acc = acc_2
# CHECK: v3 = tf.reshard(acc, layout=(132 @ cta.block, 128), storage="gmem")
# CHECK: return v3
