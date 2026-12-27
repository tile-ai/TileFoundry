"""A value-less mesh region that two live values escape."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="multi_escape",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2),),
)
class MultiEscape:
    @func
    def multi_escape(x: Tensor[(2,), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("tile",)) as _mesh:
            first = tf.relu(x)
            second = tf.relu(first)
        return first, second

# RUN: roundtrip %s:MultiEscape | filecheck %s
# CHECK: @module(entry="multi_escape", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2),))
# CHECK: class MultiEscape:
# CHECK: @func
# CHECK: def multi_escape(
# CHECK: x: Tensor[(2,), "f32"]
# CHECK: ):
# CHECK: with Mesh(("cta",), layout=(2,), names=("tile",)) as cta:
# CHECK: first = tf.relu(x)
# CHECK: second = tf.relu(first)
# CHECK: return (first, second)
