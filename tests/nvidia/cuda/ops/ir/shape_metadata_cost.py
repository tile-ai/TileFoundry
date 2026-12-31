# RUN: roundtrip %s:FullLike
# RUN: tilefoundry analyze %s:FullLike %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: tilefoundry analyze %s:Rank %t.1.json --compute-cost --memory --json --dim runtime_shape=7
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines
# RUN: tilefoundry analyze %s:ShapeOf %t.2.json --compute-cost --memory --json --dim runtime_shape=7
# RUN: json_facts %t.2.json | filecheck %s --check-prefix=COST2 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 2
# COST0: $.functions[0].calls[0].memory.operands[0].read = 0
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 0
# COST0: $.functions[0].calls[0].memory.operands[1].write = 128
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 0
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 128
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 0
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 128
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 0
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 128
# COST1: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST1: $.functions[0].calls[0].memory.operands length = 2
# COST1: $.functions[0].calls[0].memory.operands[0].read = 0
# COST1: $.functions[0].calls[0].memory.operands[0].type = "f32[7,4] gmem"
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 0
# COST1: $.functions[0].calls[0].memory.operands[1].write = 0
# COST1: $.functions[0].calls[0].memory.traffic = {}
# COST2: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST2: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST2: $.functions[0].calls[0].memory.operands length = 2
# COST2: $.functions[0].calls[0].memory.operands[0].read = 0
# COST2: $.functions[0].calls[0].memory.operands[0].type = "f32[7,4] gmem"
# COST2: $.functions[0].calls[0].memory.operands[0].write = 0
# COST2: $.functions[0].calls[0].memory.operands[1].read = 0
# COST2: $.functions[0].calls[0].memory.operands[1].write = 0
# COST2: $.functions[0].calls[0].memory.traffic = {}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Rank_runtime_shape = DimVar('runtime_shape', 1, 8)
ShapeOf_runtime_shape = DimVar('runtime_shape', 1, 8)


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class FullLike:

    @func
    def run(x0: Tensor[(4, 8), 'f32']):
        result = tf.full_like(x0, value=0.0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Rank:

    @func
    def run(x0: Tensor[(Rank_runtime_shape, 4), 'f32']):
        result = tf.rank(x0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class ShapeOf:

    @func
    def run(x0: Tensor[(ShapeOf_runtime_shape, 4), 'f32']):
        result = tf.shape_of(x0)
        return result
