"""A concat list with a starred element."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="starred", target=cpu.Target())
class ConcatStarred:
    @func
    def starred(a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.concat([a, *[b]], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: variadic input sequences do not support starred expansion (role 'inputs') at {{.*}}/parser_concat_starred.py:[[# @LINE - 3]]:26
