"""A mesh region whose with result and escaping assignment are one value."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="valueful_escape",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2),),
)
class ValuefulEscape:
    @func
    def valueful_escape(x: Tensor[(2,), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("tile",)) as _mesh:
            value = tf.relu(x)
            for _index in tf.tile(2, 1):
                value = tf.relu(value)
        return value

# RUN: roundtrip %s:ValuefulEscape | filecheck %s
# CHECK: @module(entry="valueful_escape", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2),))
# CHECK: class ValuefulEscape:
# CHECK: @func
# CHECK: def valueful_escape(
# CHECK: x: Tensor[(2,), "f32"]
# CHECK: ) -> Tensor[(2,), "f32"]:
# CHECK: with Mesh(("cta",), layout=(2,), names=("tile",)) as cta:
# CHECK: value = tf.relu(x)
# CHECK: for _index in range(2):
# CHECK: value_2 = tf.relu(value)
# CHECK: value = value_2
# CHECK: return value
