"""A return annotation that checks the layout a reshard in the body infers."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2),))
def annotated(
    x: Tensor[(8, 16), "f32"],
) -> Tensor[(8, 16), "f32"]:
    with Mesh(("cta",), layout=(2,), names=("lane",)) as cta:
        return tf.reshard(x, (8 @ cta.lane, 16), "gmem")

# RUN: roundtrip %s:annotated | filecheck %s
# CHECK: @module(entry="annotated", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2),))
# CHECK: class annotated:
# CHECK: cta = Mesh(("cta",), layout=(2,), names=("lane",))
# CHECK: @func
# CHECK: def annotated(
# CHECK: x: Tensor[(8, 16), "f32"]
# CHECK: ) -> Tensor[(8, 16), "f32", (2 @ cta.lane, 4, 16)]:
# CHECK: with cta:
# CHECK: v0 = tf.reshard(x, layout=(2 @ cta.lane, 4, 16), storage="gmem")
# CHECK: return v0
