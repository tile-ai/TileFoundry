# RUN: roundtrip %s:Arange
# RUN: tilefoundry analyze %s:Arange %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 1
# COST0: $.functions[0].calls[0].memory.operands[0].read = 0
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.traffic = {}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class Arange:

    @func
    def run():
        result = tf.arange(type=Tensor[(3,), 'i64'], start=2, step=2)
        return result
