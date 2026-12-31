# RUN: roundtrip %s:DimsSharingAName
# RUN: roundtrip %s:DimsSharingAName | filecheck %s
# RUN: roundtrip %s:SuffixNamedLikeParameter | filecheck %s --check-prefix=PARAMS

# CHECK-DAG: _N_3 = DimVar("N", 1, 8)
# CHECK-DAG: _N_2 = DimVar("N_2", 1, 4)
# CHECK-DAG: Tensor[(_N_3,), "f32"]

# PARAMS: _x_3 = DimVar("x", 1, 16)
# PARAMS: u = T.alloc_tensor(tensor_type=Tensor[(_x_3,), "f32", "rmem"])

"""Two dimensions named N with other bounds, in two functions, and a third named N_2.

Then two named x, where a parameter of the second function already has the suffix `_x_2`.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 8)
WIDE_N = DimVar("N", 1, 16)
N_2 = DimVar("N_2", 1, 4)
X = DimVar("x", 1, 8)
WIDE_X = DimVar("x", 1, 16)


@module(entry="first", target=cpu.Target())
class DimsSharingAName:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(N,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(a: Tensor[(2 * WIDE_N,), "f32"], b: Tensor[(N_2,), "f32"]):
        return


@module(entry="second", target=cpu.Target())
class SuffixNamedLikeParameter:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(X,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(_x_2: Tensor[(), "i64"], a: Tensor[(WIDE_X,), "f32"]):
        u = T.alloc_tensor(Tensor[(WIDE_X,), "f32", "rmem"])
        return
