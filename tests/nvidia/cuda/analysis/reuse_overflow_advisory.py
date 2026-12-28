# RUN: tilefoundry analyze %s:CausalOverflow %t.json --memory --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# CHECK: $.functions[0].function_records.memory.advisories length = {{[1-9]}}

from dataclasses import replace

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
_TIGHT_L2 = cuda.Target(replace(_H200.device, l2_capacity_bytes=1024 * 1024), architecture=_H200.architecture)


@module(entry="read", target=_TIGHT_L2, topologies=(Topology("cta", 4),))
class CausalOverflow:
    @func
    def read(x: Tensor[(4 * 131072,), "f32"]):
        with Mesh(("cta",), layout=(4,), names=("t",)) as cta:
            result = tf.zeros(Tensor[(131072,), "f32", (131072,), "rmem"])
            for n in range(cta.t, 4):
                result = tf.reshard(x[n * 131072 : n * 131072 + 131072], (131072,), "rmem")
            return result
