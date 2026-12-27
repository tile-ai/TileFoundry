"""A matmul with a misspelled attribute keyword."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="refused", target=cpu.Target())
class MatmulMisspelledAttribute:
    @func
    def refused(a: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]):
        return tf.matmul(a, b, a_layoutt="MK")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: op_call: matmul has no attribute 'a_layoutt'; its attributes are: a_layout, b_layout, out_dtype (role 'return_value') at {{.*}}/parser_matmul_misspelled_attribute.py:[[# @LINE - 3]]:16
