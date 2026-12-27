"""A literal index written with true division."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="stage", target=cpu.Target())
class LiteralIndexDivision:
    @func
    def stage(x: Tensor[(1, 256, 64), "f32"]):
        return x[:, 8 / 2, :]

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: index arithmetic uses //, not / (role 'subscript_index') at {{.*}}/parser_literal_index_division.py:[[# @LINE - 3]]:21
