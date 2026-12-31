# RUN: roundtrip %s:NoScope
# RUN: tilefoundry analyze %s:NoScope %t.json --memory --compute-cost --roofline --topology thread --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].function_records["compute-cost"].flops.f32.per_unit[1] = 128
# CHECK: $.functions[0].function_records["compute-cost"].flops.f32.total = 128
# CHECK: $.functions[0].function_records.memory.footprint.buffers keys = ["v0", "x"]
# CHECK: $.functions[0].function_records.memory.footprint.buffers.v0.gmem.total = 512
# CHECK: $.functions[0].function_records.memory.footprint.buffers.x.gmem.total = 512
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.read = 1024
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.write = 512
# CHECK: $.functions[0].function_records.roofline.memory_ns = 1

"""An add written outside any mesh scope."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 2), Topology("thread", 4))


@module(entry="f", target=_TARGET, topologies=_TOPOLOGIES)
class NoScope:
    @func
    def f(x: Tensor[(8, 16), "f32"]):
        return x + x
