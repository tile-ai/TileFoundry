# RUN: roundtrip %s:ExpIsSpecialFunctionWork
# RUN: tilefoundry analyze %s:ExpIsSpecialFunctionWork %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: tilefoundry analyze %s:NegOverRealsIsFloatingPointWork %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops keys = ["special"]
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.special.logical = 8
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.special.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.special.per_unit[0] = 8
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops.special.total = 8
# COST0: $.functions[0].calls[0].memory.operands length = 2
# COST0: $.functions[0].calls[0].memory.operands[0].read = 32
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 0
# COST0: $.functions[0].calls[0].memory.operands[1].write = 32
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# COST1: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 8
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 8
# COST1: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 8
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST1: $.functions[0].calls[0].memory.operands length = 2
# COST1: $.functions[0].calls[0].memory.operands[0].read = 32
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 0
# COST1: $.functions[0].calls[0].memory.operands[1].write = 32
# COST1: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.read = 32
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class ExpIsSpecialFunctionWork:

    @func
    def run(x0: Tensor[(8,), 'f32']):
        result = tf.exp(x0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class NegOverRealsIsFloatingPointWork:

    @func
    def run(x0: Tensor[(8,), 'f32']):
        result = tf.neg(x0)
        return result
