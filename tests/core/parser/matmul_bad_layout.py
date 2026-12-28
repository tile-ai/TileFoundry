"""Matmul layout attributes accept the two declared spellings."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="invalid_layout", target=cpu.Target())
class MatmulBadBLayout:
    @func
    def invalid_layout(
        a: Tensor[(2, 3), "f32"], b: Tensor[(3, 4), "f32"]
    ) -> Tensor[(2, 4), "f32"]:
        return tf.matmul(a, b, b_layout="bad")

# RUN: not as_script %s:MatmulBadBLayout 2>&1 | filecheck %s --check-prefix=BLAYOUT
# BLAYOUT: ParseError: b_layout must be one of 'NK', 'KN', got 'bad' (role 'return_value') at {{.*}}/matmul_bad_layout.py:[[# @LINE - 3]]:16


@module(entry="invalid_layout", target=cpu.Target())
class MatmulBadALayout:
    @func
    def invalid_layout(
        a: Tensor[(2, 3), "f32"], b: Tensor[(3, 4), "f32"]
    ) -> Tensor[(2, 4), "f32"]:
        return tf.matmul(a, b, a_layout="bad")

# RUN: not as_script %s:MatmulBadALayout 2>&1 | filecheck %s --check-prefix=ALAYOUT
# ALAYOUT: ParseError: a_layout must be one of 'MK', 'KM', got 'bad' (role 'return_value') at {{.*}}/matmul_bad_layout.py:[[# @LINE - 3]]:16
