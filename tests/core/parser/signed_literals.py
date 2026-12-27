"""Signed literals, which are constants, and a negated value, which is a call."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="negative_float_literal", target=cpu.Target())
class NegativeFloatLiteral:
    @func
    def negative_float_literal(x: Tensor[(), "f32"]):
        return -1.0


@module(entry="negative_integer_literal", target=cpu.Target())
class NegativeIntegerLiteral:
    @func
    def negative_integer_literal(x: Tensor[(), "f32"]):
        return -3


@module(entry="negative_infinity_literal", target=cpu.Target())
class NegativeInfinityLiteral:
    @func
    def negative_infinity_literal(x: Tensor[(), "f32"]):
        return -1e999


@module(entry="negated_value", target=cpu.Target())
class NegatedValue:
    @func
    def negated_value(x: Tensor[(), "f32"]):
        return -x

# RUN: roundtrip %s:NegativeFloatLiteral | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="negative_float_literal", target=cpu.Target())
# CHECK0: class NegativeFloatLiteral:
# CHECK0: @func
# CHECK0: def negative_float_literal(
# CHECK0: x: Tensor[(), "f32"]
# CHECK0: ) -> Tensor[(), "f32", "umat"]:
# CHECK0: v0 = -1.0
# CHECK0: return v0
# RUN: roundtrip %s:NegativeIntegerLiteral | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="negative_integer_literal", target=cpu.Target())
# CHECK1: class NegativeIntegerLiteral:
# CHECK1: @func
# CHECK1: def negative_integer_literal(
# CHECK1: x: Tensor[(), "f32"]
# CHECK1: ) -> Tensor[(), "i64", "umat"]:
# CHECK1: v0 = -3
# CHECK1: return v0
# RUN: roundtrip %s:NegativeInfinityLiteral | filecheck %s --check-prefix=CHECK2
# CHECK2: @module(entry="negative_infinity_literal", target=cpu.Target())
# CHECK2: class NegativeInfinityLiteral:
# CHECK2: @func
# CHECK2: def negative_infinity_literal(
# CHECK2: x: Tensor[(), "f32"]
# CHECK2: ) -> Tensor[(), "f32", "umat"]:
# CHECK2: v0 = -1e999
# CHECK2: return v0
# RUN: roundtrip %s:NegatedValue | filecheck %s --check-prefix=CHECK3
# CHECK3: @module(entry="negated_value", target=cpu.Target())
# CHECK3: class NegatedValue:
# CHECK3: @func
# CHECK3: def negated_value(
# CHECK3: x: Tensor[(), "f32"]
# CHECK3: ) -> Tensor[(), "f32"]:
# CHECK3: v0 = tf.neg(x)
# CHECK3: return v0
