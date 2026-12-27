"""A concat list comprehension with a filter."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rejected", target=cpu.Target())
class ComprehensionFilter:
    @func
    def rejected(x: Tensor[(1, 4), "f32"]) -> Tensor[(1, 4), "f32"]:
        return tf.concat([x for index in range(1) if index], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic list comprehension does not support filters or async generators (role 'inputs')
