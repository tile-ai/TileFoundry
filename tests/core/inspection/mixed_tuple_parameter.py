# RUN: roundtrip %s:MixedTupleParameter
# RUN: roundtrip %s:MixedTupleParameter | filecheck %s

# CHECK-DAG: _M = DimVar("M", 1, 8)
# CHECK-DAG: N_2 = DimVar("N", 1, 8)
# CHECK-DAG: saved: Tuple[

"""A TIR tuple parameter with a symbolic dimension, beside HIR functions whose Ns differ."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M = DimVar("M", 1, 8)
N = DimVar("N", 1, 8)
WIDE_N = DimVar("N", 1, 16)


@module(entry="h", target=cpu.Target())
class MixedTupleParameter:
    @func
    def h(a: Tensor[(N,), "f32"]):
        return a

    @func
    def g(a: Tensor[(WIDE_N,), "f32"]):
        return a

    @prim_func(target=cpu.Target())
    def t(saved: Tuple[Tensor[(M,), "f32"], Tensor[(WIDE_N,), "f32"]]):
        return
