# RUN: verify %s:SymbolicMeshParameter
# RUN: roundtrip %s:SymbolicMeshParameter


"""A TIR parameter split over a cta topology of symbolic size, so its mesh prints with `M` in it."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

M = DimVar('M', 4, 64)
OWNERS = cpu.Target().storage_owners
SPLIT = ShardLayout.from_logical(
    (8,), Mesh((Topology('cta', M),), Layout((4,)), ('c',)), (Split(0),), storage='gmem', owners=OWNERS
)


@module(entry='pick', target=cpu.Target())
class SymbolicMeshParameter:
    @prim_func(target=cpu.Target())
    def pick(split: Tensor[(8,), 'f32', SPLIT]):
        return
