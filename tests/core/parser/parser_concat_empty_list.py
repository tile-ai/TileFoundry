"""A concat over an empty input list."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="empty", target=cpu.Target())
class ConcatEmptyList:
    @func
    def empty(x: Tensor[(1, 4), "f32"]) -> Tensor[(1, 4), "f32"]:
        return tf.concat([], axis=0)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Concat: Concat requires at least one input
# CHECK: at {{.*}}/parser_concat_empty_list.py:[[# @LINE - 4]]:16
