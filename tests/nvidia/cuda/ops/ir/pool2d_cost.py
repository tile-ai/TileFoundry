# RUN: roundtrip %s:Global
# RUN: tilefoundry analyze %s:Global %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 8192
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 8192
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 8192
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 2
# COST0: $.functions[0].calls[0].memory.operands[0].read = 32768
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 0
# COST0: $.functions[0].calls[0].memory.operands[1].write = 8192
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 32768
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 8192
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 32768
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 8192
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 32768
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 8192

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Global:

    @func
    def run(x0: Tensor[(1, 32, 16, 16), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result
