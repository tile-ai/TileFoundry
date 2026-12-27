"""A call to an op the tf namespace does not have."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="missing", target=cpu.Target())
class UnknownOp:
    @func
    def missing(x: Tensor[(8,), "bf16"]) -> Tensor[(8,), "bf16"]:
        return tf.no_such_op(x, x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: unsupported call 'tf.no_such_op' (2 positional, no keywords) (role 'return_value') at {{.*}}/parser_unknown_op.py:[[# @LINE - 3]]:16
