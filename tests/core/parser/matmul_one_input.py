"""A matmul given one input."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="refused", target=cpu.Target())
class MatmulOneInput:
    @func
    def refused(a: Tensor[(2, 4), "bf16"], b: Tensor[(4, 3), "bf16"]):
        return tf.matmul(a)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError:
# CHECK-NOT: pattern did not match
# CHECK-NOT: no alternative matched
# CHECK-COUNT-1: matmul takes 2 inputs, got 1
# CHECK-NOT: matmul takes 2 inputs, got 1
# CHECK-NOT: pattern did not match
# CHECK-NOT: no alternative matched
