# RUN: roundtrip %s:Where
# RUN: tilefoundry analyze %s:Where %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops keys = ["select"]
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.select.logical = 24
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.select.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.select.per_unit[0] = 24
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.select.total = 24
# COST0: $.functions[0].calls[0].memory.operands length = 4
# COST0: $.functions[0].calls[0].memory.operands[0].read = 3
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 96
# COST0: $.functions[0].calls[0].memory.operands[1].write = 0
# COST0: $.functions[0].calls[0].memory.operands[2].read = 96
# COST0: $.functions[0].calls[0].memory.operands[2].write = 0
# COST0: $.functions[0].calls[0].memory.operands[3].read = 0
# COST0: $.functions[0].calls[0].memory.operands[3].write = 96
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 195
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 195
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 96
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 195
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 96

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Where:

    @func
    def run(x0: Tensor[(2, 3, 4), 'bool'], x1: Tensor[(2, 3, 4), 'f32'], x2: Tensor[(2, 3, 4), 'f32']):
        result = tf.where(x0, x1, x2)
        return result
