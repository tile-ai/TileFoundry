"""A concat given a starred name instead of a list."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="expanded", target=cpu.Target())
class ConcatExpandedName:
    @func
    def expanded(a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        parts = (a, b)
        return tf.concat(*parts, axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic inputs require an explicit list, tuple, or supported list comprehension (role 'return_value') at {{.*}}/parser_concat_expanded_name.py:[[# @LINE - 3]]:26
