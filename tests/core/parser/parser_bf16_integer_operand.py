"""A bf16 tensor added to an integer literal, which is i64."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="add_integer", target=cpu.Target())
class Bf16IntegerOperand:
    @func
    def add_integer(x: Tensor[(8,), "bf16"]) -> Tensor[(8,), "bf16"]:
        return x + 1

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: Binary ADD: dtype mismatch (bf16 vs i64); operands are never promoted, and a Python literal is f32 or i64 like any other. Write the dtype you want: tf.cast(<operand>, dtype='bf16'). See `tilefoundry spec dsl binary`
# CHECK: at {{.*}}/parser_bf16_integer_operand.py:[[# @LINE - 4]]:16
