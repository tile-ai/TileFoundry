# RUN: roundtrip %s:Ceildiv | filecheck %s --check-prefix=CEILDIV
# RUN: roundtrip %s:SharedName | filecheck %s --check-prefix=SHARED

# CEILDIV-DAG: _N = DimVar("N", 4, 32)
# CEILDIV-DAG: _D = DimVar("D", 1, 4)
# CEILDIV: topologies=(Topology("cta", ceildiv(_N, _D)),)

# SHARED-DAG: _N = DimVar("N", 4, 32)
# SHARED-DAG: _N_2 = DimVar("N", 1, 16)
# SHARED: topologies=(Topology("cta", _N),)
# SHARED: def f(a: Tensor[(_N_2,), "f32"]):

"""A module topology of symbolic size names the dimensions the file header declares."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

N = DimVar("N", 4, 32)
D = DimVar("D", 1, 4)
WIDE_N = DimVar("N", 1, 16)


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", ceildiv(N, D)),))
class Ceildiv:
    @prim_func(target=cpu.Target())
    def f(a: Tensor[(8,), "f32"]):
        return


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", N),))
class SharedName:
    @prim_func(target=cpu.Target())
    def f(a: Tensor[(WIDE_N,), "f32"]):
        return
