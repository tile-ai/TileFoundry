"""A matmul whose b_layout literal names no layout."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="invalid_layout", target=cpu.Target())
class MatmulBadLayout:
    @func
    def invalid_layout(
        a: Tensor[(2, 3), "f32"], b: Tensor[(3, 4), "f32"]
    ) -> Tensor[(2, 4), "f32"]:
        return tf.matmul(a, b, b_layout="bad")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: b_layout must be one of 'NK', 'KN', got 'bad' (role 'return_value') at {{.*}}/parser_matmul_bad_layout.py:[[# @LINE - 3]]:16
