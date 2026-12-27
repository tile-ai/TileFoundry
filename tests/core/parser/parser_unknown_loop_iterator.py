"""A loop over an iterator that is neither tf.tile nor range."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="looping", target=cpu.Target())
class UnknownLoopIterator:
    @func
    def looping(x: Tensor[(10, 4), "f32"], seed: Tensor[(4, 4), "f32"]):
        out = tf.add(seed, seed)
        for row in steps(1, 2):
            out = tf.add(x[row, :], seed)
        return out

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: loop_header: loop iterator must be tf.tile(...) or range(...) at {{.*}}/parser_unknown_loop_iterator.py:[[# @LINE - 5]]:9
