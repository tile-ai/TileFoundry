"""A concat given its inputs as separate positional arguments."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="direct", target=cpu.Target())
class ConcatDirectInputs:
    @func
    def direct(a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.concat(a, b, axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic operations require exactly one list, tuple, or supported list-comprehension input sequence (role 'return_value') at {{.*}}/parser_concat_direct_inputs.py:[[# @LINE - 3]]:16
