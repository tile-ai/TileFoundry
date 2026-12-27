"""Layouts the printer writes with negative literals: a stride ``-1`` and an offset ``-32``."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="backward", target=cpu.Target())
class Backward:
    @func
    def backward(
        x: Tensor[(32,), "f32", ((32,), (-1,)) + 31], y: Tensor[(32,), "f32", ((32,), (1,)) + -32]
    ):
        return x

# RUN: roundtrip %s:Backward | filecheck %s
# CHECK: @module(entry="backward", target=cpu.Target())
# CHECK: class Backward:
# CHECK: @func
# CHECK: def backward(
# CHECK: x: Tensor[(32,), "f32", ((32,), (-1,)) + 31],
# CHECK: y: Tensor[(32,), "f32", (32,) + -32]
# CHECK: ) -> Tensor[(32,), "f32", ((32,), (-1,)) + 31]:
# CHECK: return x
