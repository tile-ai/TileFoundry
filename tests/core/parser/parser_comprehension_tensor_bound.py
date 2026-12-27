"""A concat list comprehension over a range bounded by a tensor."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rejected", target=cpu.Target())
class ComprehensionTensorBound:
    @func
    def rejected(x: Tensor[(1, 4), "f32"]) -> Tensor[(1, 4), "f32"]:
        return tf.concat([x for index in range(x)], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic list comprehension range arguments must be static integers (role 'inputs') at {{.*}}/parser_comprehension_tensor_bound.py:[[# @LINE - 3]]:48
