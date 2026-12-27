"""A matmul given six positional arguments."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="refused", target=cpu.Target())
class MatmulSixArguments:
    @func
    def refused(a: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]):
        return tf.matmul(a, b, "MK", "KN", "f32", "KN")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: op_call: matmul takes at most 5 positional arguments, got 6 (role 'return_value') at {{.*}}/parser_matmul_six_arguments.py:[[# @LINE - 3]]:16
