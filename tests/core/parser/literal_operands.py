"""A float literal operand and an explicit cast that gives a literal the operand dtype."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="add_literal", target=cpu.Target())
class FloatLiteral:
    @func
    def add_literal(x: Tensor[(8,), "f32"]) -> Tensor[(8,), "f32"]:
        return x + 1.0


@module(entry="scale", target=cpu.Target())
class CastLiteral:
    @func
    def scale(x: Tensor[(8,), "bf16"]) -> Tensor[(8,), "bf16"]:
        return x * tf.cast(-0.5, dtype="bf16")

# RUN: roundtrip %s:FloatLiteral | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="add_literal", target=cpu.Target())
# CHECK0: class FloatLiteral:
# CHECK0: @func
# CHECK0: def add_literal(
# CHECK0: x: Tensor[(8,), "f32"]
# CHECK0: ) -> Tensor[(8,), "f32"]:
# CHECK0: v0 = 1.0
# CHECK0: v1 = tf.add(x, v0)
# CHECK0: return v1
# RUN: roundtrip %s:CastLiteral | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="scale", target=cpu.Target())
# CHECK1: class CastLiteral:
# CHECK1: @func
# CHECK1: def scale(
# CHECK1: x: Tensor[(8,), "bf16"]
# CHECK1: ) -> Tensor[(8,), "bf16"]:
# CHECK1: v0 = -0.5
# CHECK1: v1 = tf.cast(v0, dtype="bf16")
# CHECK1: v2 = tf.mul(x, v1)
# CHECK1: return v2
