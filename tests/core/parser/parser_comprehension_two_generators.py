"""A concat list comprehension with two generators."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rejected", target=cpu.Target())
class ComprehensionTwoGenerators:
    @func
    def rejected(x: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.concat([x for first in range(1) for second in range(2)], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic list comprehension supports exactly one generator (role 'inputs') at {{.*}}/parser_comprehension_two_generators.py:[[# @LINE - 3]]:26
