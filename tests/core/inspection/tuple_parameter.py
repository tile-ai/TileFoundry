# RUN: roundtrip %s:TupleParameter
# RUN: roundtrip %s:TupleParameter | filecheck %s

# CHECK-DAG: saved: Tuple[

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M = DimVar('M', 1, 8)
N = DimVar('N', 1, 8)


@module(entry='pick', target=cpu.Target())
class TupleParameter:
    @prim_func(target=cpu.Target())
    def pick(saved: Tuple[Tensor[(M,), 'f32'], Tuple[Tensor[(N * 2,), 'f32']]]):
        return
