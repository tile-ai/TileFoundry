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
# CHECK0: {{.*}} = -1.0
# RUN: roundtrip %s:NegativeIntegerLiteral | filecheck %s --check-prefix=CHECK1
# CHECK1: {{.*}} = -3
# RUN: roundtrip %s:NegativeInfinityLiteral | filecheck %s --check-prefix=CHECK2
# CHECK2: {{.*}} = -1e999
# RUN: roundtrip %s:NegatedValue | filecheck %s --check-prefix=CHECK3
# CHECK3: tf.neg(x)
