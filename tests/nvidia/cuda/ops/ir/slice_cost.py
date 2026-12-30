# RUN: roundtrip %s:SliceCoordinates
# RUN: tilefoundry analyze %s:SliceCoordinates %t.report.json --compute-cost --memory --json
# RUN: json_facts %t.report.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].calls[0]["compute-cost"].flops = {}
# CHECK: $.functions[0].calls[0].memory.operands length = 3
# CHECK: $.functions[0].calls[0].memory.operands[0].read = 0
# CHECK: $.functions[0].calls[0].memory.operands[0].write = 0
# CHECK: $.functions[0].calls[0].memory.operands[1].read = 32
# CHECK: $.functions[0].calls[0].memory.operands[1].write = 0
# CHECK: $.functions[0].calls[0].memory.operands[2].read = 0
# CHECK: $.functions[0].calls[0].memory.operands[2].write = 0
# CHECK: $.functions[0].calls[0].memory.traffic keys = ["rmem"]
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.logical.read = 32
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.logical.write = 0
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.per_unit[0].read = 32
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.per_unit[0].write = 0
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.total.read = 32
# CHECK: $.functions[0].calls[0].memory.traffic.rmem.total.write = 0

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class SliceCoordinates:
    @func
    def run(source: Tensor[(64, 8, 6, 16), "f32"]):
        return source[:, :, 4:5, :]
