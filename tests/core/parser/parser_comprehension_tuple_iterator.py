"""A concat list comprehension over a tuple instead of a range."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="rejected", target=cpu.Target())
class ComprehensionTupleIterator:
    @func
    def rejected(x: Tensor[(1, 4), "f32"]) -> Tensor[(1, 4), "f32"]:
        return tf.concat([x for index in (0,)], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic list comprehension requires range with 1 to 3 static integer arguments (role 'inputs') at {{.*}}/parser_comprehension_tuple_iterator.py:[[# @LINE - 3]]:42
