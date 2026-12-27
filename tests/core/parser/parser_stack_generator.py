"""A stack over a generator expression."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="generator", target=cpu.Target())
class StackGenerator:
    @func
    def generator(x: Tensor[(2, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.stack((x[index] for index in range(2)), axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic inputs do not support generator expressions; use a list comprehension (role 'return_value') at {{.*}}/parser_stack_generator.py:[[# @LINE - 3]]:25
