# RUN: roundtrip %s:WithScope
# RUN: tilefoundry analyze %s:WithScope %t.json --memory --compute-cost --roofline --topology thread --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].function_records["compute-cost"].flops.f32.per_unit[1] = 32
# CHECK: $.functions[0].function_records["compute-cost"].flops.f32.total = 256
# CHECK: $.functions[0].function_records.memory.footprint.buffers keys = ["v2", "x"]
# CHECK: $.functions[0].function_records.memory.footprint.buffers.v2.gmem.total = 1024
# CHECK: $.functions[0].function_records.memory.footprint.buffers.x.gmem.total = 1024
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.read = 1024
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.write = 1024
# CHECK: $.functions[0].function_records.roofline.memory_ns = 1

"""An add sharded over the threads of a cta x thread scope."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 2), Topology("thread", 4))


@module(entry="f", target=_TARGET, topologies=_TOPOLOGIES)
class WithScope:
    @func
    def f(x: Tensor[(8, 16), "f32"]):
        with Mesh(("cta",), (2,), ("tile",)) as _cta:
            with Mesh(("thread",), (4,), ("t",)) as thread:
                local = tf.reshard(x, (8, 16 @ thread.t), "rmem")
                return tf.reshard(local + local, (8, 16), "gmem")
