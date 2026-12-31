from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 7)


@module(entry="run", target=cpu.Target())
class ConstantPastI64Shape:
    @func
    def run(x: Tensor[(4 + (N - 9223372036854775807 - 2),), "f32"]):
        return x

# RUN: roundtrip %s:ConstantPastI64Shape | filecheck %s
# CHECK: N - 9223372036854775805
