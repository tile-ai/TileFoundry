# RUN: roundtrip %s:UmatOperand
# RUN: tilefoundry analyze %s:UmatOperand %t.json --memory --operands --json
# RUN: json_facts %t.json | filecheck %s
# CHECK: $.functions[0].calls[0].memory.operands[0].type = "i64[] umat"

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class UmatOperand:
    @func
    def run(source: Tensor[(), "i64", "umat"]):
        return source + source
