"""A bf16 tensor added to a float literal, which is f32."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="add_literal", target=cpu.Target())
class Bf16FloatLiteral:
    @func
    def add_literal(x: Tensor[(8,), "bf16"]) -> Tensor[(8,), "bf16"]:
        return x + 1.0

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: Binary ADD: dtype mismatch (bf16 vs f32); operands are never promoted, and a Python literal is f32 or i64 like any other. Write the dtype you want: tf.cast(<operand>, dtype='bf16'). See `tilefoundry spec dsl binary`
# CHECK: at {{.*}}/parser_bf16_float_literal.py:[[# @LINE - 4]]:16
