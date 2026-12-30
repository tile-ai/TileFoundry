# RUN: verify %s:DimsSharingAName
# RUN: roundtrip %s:DimsSharingAName | filecheck %s

# CHECK-DAG: _N_3 = DimVar("N", 1, 8)
# CHECK-DAG: _N_2 = DimVar("N_2", 1, 4)
# CHECK-DAG: Tensor[(_N_3,), "f32"]

"""Two dimensions named N with other bounds, in two functions, and a third named N_2."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 8)
WIDE_N = DimVar("N", 1, 16)
N_2 = DimVar("N_2", 1, 4)


@module(entry="first", target=cpu.Target())
class DimsSharingAName:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(N,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(a: Tensor[(2 * WIDE_N,), "f32"], b: Tensor[(N_2,), "f32"]):
        return
