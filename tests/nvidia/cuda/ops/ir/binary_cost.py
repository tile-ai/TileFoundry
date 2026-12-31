# RUN: roundtrip %s:AddOverRealsIsFloatingPointWork
# RUN: tilefoundry analyze %s:AddOverRealsIsFloatingPointWork %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: tilefoundry analyze %s:LtOverRealsIsAPredicate %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops keys = ["f32"]
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.logical = 8
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit length = 1
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = 8
# COST0: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 8
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 3
# COST0: $.functions[0].calls[0].memory.operands[0].read = 32
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 32
# COST0: $.functions[0].calls[0].memory.operands[1].write = 0
# COST0: $.functions[0].calls[0].memory.operands[2].read = 0
# COST0: $.functions[0].calls[0].memory.operands[2].write = 32
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 64
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 64
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 32
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 64
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 32
# COST1: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops keys = ["predicate"]
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops.predicate.logical = 8
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops.predicate.per_unit length = 1
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops.predicate.per_unit[0] = 8
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops.predicate.total = 8
# COST1: $.functions[0].calls[0].memory.operands length = 3
# COST1: $.functions[0].calls[0].memory.operands[0].read = 32
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 32
# COST1: $.functions[0].calls[0].memory.operands[1].write = 0
# COST1: $.functions[0].calls[0].memory.operands[2].read = 0
# COST1: $.functions[0].calls[0].memory.operands[2].write = 1
# COST1: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 64
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 64
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.read = 64
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.write = 1

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class AddOverRealsIsFloatingPointWork:

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(8,), 'f32']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class LtOverRealsIsAPredicate:

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(8,), 'f32']):
        result = tf.cmp_lt(x0, x1)
        return result
