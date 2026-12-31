# RUN: roundtrip %s:FullSlice
# RUN: tilefoundry analyze %s:FullSlice | filecheck %s --check-prefix=SLICE
# RUN: tilefoundry analyze %s:SymbolicNeg --dim S_ti=5 | filecheck %s --check-prefix=UNARY

# SLICE: sliced = {{.*}}  # Tensor[(1, 4, 32, 128), "bf16"]{{$}}
# SLICE: result = {{.*}}  # Tensor[(1, 4, 32, 128), "bf16"]{{$}}
# UNARY: result = {{.*}}  # Tensor[(5, 8), "f32"]{{$}}

"""A full slice broadcasts with its source. Negation preserves a symbolic extent."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_SEQ = DimVar("S_ti", 1, 7)


@module(entry="run", target=cpu.Target())
class FullSlice:
    @func
    def run(x: Tensor[(1, 4, 32, 128), "bf16"]):
        sliced = x[0:1, 0:4, 0:32, 0:128]
        result = sliced + x
        return result


@module(entry="run", target=cpu.Target())
class SymbolicNeg:
    @func
    def run(x: Tensor[(_SEQ, 8), "f32"]):
        result = -x
        return result
