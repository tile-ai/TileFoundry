# RUN: roundtrip %s:_Agreeing
# RUN: tilefoundry analyze %s:_Agreeing %t.json --compute-cost --memory --dim child_topology_extent=132 --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].calls[0].callee_ref = "declared"
# CHECK: $.functions[0].calls[0].memory.traffic.gmem.total.write = 128
# CHECK: $.functions[0].function_records["compute-cost"].flops.f32.total = 32
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.write = 128

"""A root and a child that both declare the same symbolic cta hierarchy."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = "nvidia.h200_sxm"
extent = DimVar("child_topology_extent", 1, 132)
hierarchy = (Topology("cta", extent),)


@module(entry="run", topologies=hierarchy)
class _Declared:
    @func
    def run(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return tf.add(x, x)


@module(entry="fused", target=cuda.Target(_H200), topologies=hierarchy)
class _Agreeing:
    declared = _Declared

    @func
    def fused(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return declared(x)
