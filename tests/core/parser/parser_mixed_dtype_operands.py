"""A bf16 tensor added to an f32 tensor."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="mixed", target=cpu.Target())
class MixedDtypeOperands:
    @func
    def mixed(x: Tensor[(8,), "bf16"]) -> Tensor[(8,), "f32"]:
        return x + tf.cast(x, "f32")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: Binary ADD: dtype mismatch (bf16 vs f32); operands are never promoted, and a Python literal is f32 or i64 like any other. Write the dtype you want: tf.cast(<operand>, dtype='bf16'). See `tilefoundry spec dsl binary`
# CHECK: at {{.*}}/parser_mixed_dtype_operands.py:[[# @LINE - 4]]:16
