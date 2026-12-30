# RUN: roundtrip %s:SymbolicArange
# RUN: tilefoundry analyze %s:SymbolicArange --dim arange_n=8 | filecheck %s
# RUN: evaluate %s:SymbolicArange %s:Reference --dim arange_n=8

# CHECK: tf.arange(type=Tensor[(4,), "i32"], start=1, step=2)  # Tensor[(4,), "i32"]{{$}}

"""An arange whose extent is a ceildiv of a runtime dimension."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_N = DimVar("arange_n", 1, 16)


@module(entry="_symbolic_arange", target=cuda.Target("nvidia.h200_sxm"))
class SymbolicArange:
    @func
    def _symbolic_arange(x: Tensor[(_N,), "f32"]):
        return tf.arange(Tensor[(ceildiv(_N - 1, 2),), "i32"], start=1, step=2)


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(_N,), "f32"]):
        return tf.cast(tf.stack((1, 3, 5, 7), axis=0), "i32")
