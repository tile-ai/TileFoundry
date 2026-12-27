"""A host function that launches a device function; ``launch`` is not an op call."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="host", target=cpu.Target(), topologies=(Topology("cta", 2),))
class LaunchHost:
    @func
    def device(a: Tensor[(2, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.mul(a, a)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(2, 4), "f32"], out: Tensor[(2, 4), "f32"]):
        launch(device, a, out, grid=(2, 1, 1), block=(1, 1, 1))

# RUN: roundtrip %s:LaunchHost | filecheck %s
# CHECK: @module(entry="host", target=cpu.Target(), topologies=(Topology("cta", 2),))
# CHECK: class LaunchHost:
# CHECK: @func
# CHECK: def device(
# CHECK: a: Tensor[(2, 4), "f32"]
# CHECK: ) -> Tensor[(2, 4), "f32"]:
# CHECK: v0 = tf.mul(a, a)
# CHECK: return v0
# CHECK: @prim_func(target=cpu.Target())
# CHECK: def host(a: Tensor[(2, 4), "f32"], out: Tensor[(2, 4), "f32"]):
# CHECK: launch(device, a, out, grid=(
# CHECK: 2,
# CHECK: 1,
# CHECK: 1,
# CHECK: ), block=(
# CHECK: 1,
# CHECK: 1,
# CHECK: 1,
# CHECK: ))
