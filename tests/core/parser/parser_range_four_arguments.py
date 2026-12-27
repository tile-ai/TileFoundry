"""A loop over range given four arguments."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="looping", target=cpu.Target())
class RangeFourArguments:
    @func
    def looping(x: Tensor[(10, 4), "f32"], seed: Tensor[(4, 4), "f32"]):
        out = tf.add(seed, seed)
        for row in range(1, 2, 3, 4):
            out = tf.add(x[row, :], seed)
        return out

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: loop_header: range() takes 1 to 3 arguments, got 4 at {{.*}}/parser_range_four_arguments.py:[[# @LINE - 5]]:9
