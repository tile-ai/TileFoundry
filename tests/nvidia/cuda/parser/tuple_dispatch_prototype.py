"""A dispatch prototype whose tuple return annotation is its variants' contract."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

size = DimVar("prototype_size", 1, 8)


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class TupleDispatch:
    @func
    def root(
        x: Tensor[(size,), "f32"],
    ) -> Tuple[Tensor[(size,), "f32"], Tensor[(size,), "f32"]]:
        pass

    @root.specialize(pattern.Range("prototype_size", 1, 8))
    def both(
        x: Tensor[(size,), "f32"],
    ) -> Tuple[Tensor[(size,), "f32"], Tensor[(size,), "f32"]]:
        return x, x

# RUN: as_script %s:TupleDispatch | filecheck %s
# CHECK: return (x, x)
