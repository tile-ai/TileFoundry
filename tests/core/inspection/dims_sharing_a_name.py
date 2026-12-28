# RUN: verify %s:DimsSharingAName
# RUN: roundtrip %s:DimsSharingAName | filecheck %s
# RUN: roundtrip %s:SuffixesNamedLikeParameters | filecheck %s --check-prefix=PARAMS
# RUN: roundtrip %s:SuffixesReadAlike | filecheck %s --check-prefix=READ
# RUN: roundtrip %s:DimReadLikeParameter | filecheck %s --check-prefix=LONE
# RUN: roundtrip %s:SuffixReadLikePreferred | filecheck %s --check-prefix=PREFERRED

# CHECK-DAG: _N_3 = DimVar("N", 1, 16)
# CHECK-DAG: _N_2 = DimVar("N_2", 1, 4)
# CHECK-DAG: 2 * _N_3

# PARAMS-DAG: _3 = DimVar("_", 1, 16)
# PARAMS-DAG: _x_3 = DimVar("_x", 1, 16)
# PARAMS: u = T.alloc_tensor(tensor_type=Tensor[(_3,), "f32", "rmem"])
# PARAMS-NEXT: x = T.alloc_tensor(tensor_type=Tensor[(_x_3,), "f32", "rmem"])

# READ-DAG: _K_3 = DimVar("_K", 1, 16)
# READ-DAG: _K_4 = DimVar("_K_", 1, 16)
# READ: u = T.alloc_tensor(tensor_type=Tensor[(_K_3,), "f32", "rmem"])
# READ-NEXT: v = T.alloc_tensor(tensor_type=Tensor[(_K_4,), "f32", "rmem"])

# LONE: _K_2 = DimVar("K", 1, 8)
# LONE: u = T.alloc_tensor(tensor_type=Tensor[(_K_2,), "f32", "rmem"])

# PREFERRED-DAG: _N_3 = DimVar("N", 1, 16)
# PREFERRED-DAG: _𝐍_2 = DimVar("𝐍_2", 1, 4)

"""Two dimensions named N with other bounds, in two functions, and a third named N_2.

Then two such pairs named `_` and `_x`, whose second dimensions would take `_2` and `_x_2`,
the names of two parameters of the function that sizes a local by them.

Then a pair named `_\u212a` (U+212A, the Kelvin sign, which Python reads as `K`): its second
would take `_\u212a_2`, which is the parameter `_K_2`, and `_\u212a_3` is `_K_3`, the next
suffix of a pair named `_K_`. Then a lone `\u212a`, whose `_\u212a` is the parameter `_K`.
Last, N beside `\U0001d40d_2` (U+1D40D, a bold N read as `N`): that one prefers `_N_2`, so
the second N takes `_N_3` as beside N_2. The checks write both characters as themselves.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 1, 8)
WIDE_N = DimVar("N", 1, 16)
N_2 = DimVar("N_2", 1, 4)
UNDERSCORE = DimVar("_", 1, 8)
WIDE_UNDERSCORE = DimVar("_", 1, 16)
X = DimVar("_x", 1, 8)
WIDE_X = DimVar("_x", 1, 16)
KELVIN = DimVar("_\u212a", 1, 8)
WIDE_KELVIN = DimVar("_\u212a", 1, 16)
TRAILING_K = DimVar("_K_", 1, 8)
WIDE_TRAILING_K = DimVar("_K_", 1, 16)
LONE_KELVIN = DimVar("\u212a", 1, 8)
BOLD_N_2 = DimVar("\U0001d40d_2", 1, 4)


@module(entry="first", target=cpu.Target())
class DimsSharingAName:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(N,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(a: Tensor[(2 * WIDE_N,), "f32"], b: Tensor[(N_2,), "f32"]):
        return


@module(entry="first", target=cpu.Target())
class SuffixesNamedLikeParameters:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(UNDERSCORE,), "f32"], b: Tensor[(X,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(
        _2: Tensor[(), "i64"],
        _x_2: Tensor[(), "i64"],
        a: Tensor[(WIDE_UNDERSCORE,), "f32"],
        b: Tensor[(WIDE_X,), "f32"],
    ):
        u = T.alloc_tensor(Tensor[(WIDE_UNDERSCORE,), "f32", "rmem"])
        x = T.alloc_tensor(Tensor[(WIDE_X,), "f32", "rmem"])
        return


@module(entry="first", target=cpu.Target())
class SuffixesReadAlike:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(KELVIN,), "f32"], b: Tensor[(TRAILING_K,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(
        _K_2: Tensor[(), "i64"],
        a: Tensor[(WIDE_KELVIN,), "f32"],
        b: Tensor[(WIDE_TRAILING_K,), "f32"],
    ):
        u = T.alloc_tensor(Tensor[(WIDE_KELVIN,), "f32", "rmem"])
        v = T.alloc_tensor(Tensor[(WIDE_TRAILING_K,), "f32", "rmem"])
        return


@module(entry="f", target=cpu.Target())
class DimReadLikeParameter:
    @prim_func(target=cpu.Target())
    def f(_K: Tensor[(), "i64"], b: Tensor[(LONE_KELVIN,), "f32"]):
        u = T.alloc_tensor(Tensor[(LONE_KELVIN,), "f32", "rmem"])
        return


@module(entry="first", target=cpu.Target())
class SuffixReadLikePreferred:
    @prim_func(target=cpu.Target())
    def first(a: Tensor[(N,), "f32"]):
        return

    @prim_func(target=cpu.Target())
    def second(a: Tensor[(WIDE_N,), "f32"], b: Tensor[(BOLD_N_2,), "f32"]):
        return
