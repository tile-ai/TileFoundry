"""A concat given its axis as a second positional argument."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="positional_attribute", target=cpu.Target())
class ConcatPositionalAxis:
    @func
    def positional_attribute(
        a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]
    ) -> Tensor[(2, 4), "f32"]:
        return tf.concat([a, b], 0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic operations require exactly one list, tuple, or supported list-comprehension input sequence (role 'return_value') at {{.*}}/parser_concat_positional_axis.py:[[# @LINE - 3]]:16
