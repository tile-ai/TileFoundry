# RUN: roundtrip %s:Split
# RUN: tilefoundry analyze %s:Split %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 2
# COST0: $.functions[0].calls[0].memory.operands[0].read = 96
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 0
# COST0: $.functions[0].calls[0].memory.operands[1].write = 96
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 96

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Split:

    @func
    def run(x0: Tensor[(4, 6), 'f32']):
        result = tf.split(x0, axis=1, num_splits=3)
        return result
