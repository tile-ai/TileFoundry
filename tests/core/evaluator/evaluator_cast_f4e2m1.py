from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rt", target=cpu.Target())
class CastF4e2m1:
    @func
    def rt(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f4e2m1"]:
        return tf.cast(x, "f4e2m1")

# RUN: roundtrip %s:CastF4e2m1 | filecheck %s
# CHECK: @module(entry="rt", target=cpu.Target())
# CHECK: class CastF4e2m1:
# CHECK: @func
# CHECK: def rt(
# CHECK: x: Tensor[(4,), "f32"]
# CHECK: ) -> Tensor[(4,), "f4e2m1"]:
# CHECK: v0 = tf.cast(x, dtype="f4e2m1")
# CHECK: return v0
