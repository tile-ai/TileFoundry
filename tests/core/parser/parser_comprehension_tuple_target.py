"""A concat list comprehension that unpacks into a tuple target."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rejected", target=cpu.Target())
class ComprehensionTupleTarget:
    @func
    def rejected(x: Tensor[(1, 4), "f32"]) -> Tensor[(1, 4), "f32"]:
        return tf.concat([x for first, second in range(1)], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic list comprehension requires a simple Name target (role 'inputs') at {{.*}}/parser_comprehension_tuple_target.py:[[# @LINE - 3]]:33
