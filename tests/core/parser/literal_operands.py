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
# CHECK0: [[LITERAL:v[0-9]+]] = 1.0
# CHECK0: {{.*}} = tf.add(x, [[LITERAL]])
# RUN: roundtrip %s:CastLiteral | filecheck %s --check-prefix=CHECK1
# CHECK1: tf.cast({{.*}}, dtype="bf16")
