# RUN: roundtrip %s:TestBroadcastToPlainAliases0
# RUN: tilefoundry analyze %s:TestBroadcastToPlainAliases0 %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=ALIAS0 --match-full-lines
# RUN: tilefoundry analyze %s:TestPartialAliasStatesBefore0After000 %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=ALIAS1 --match-full-lines
# RUN: tilefoundry analyze %s:TestPartialToBroadcastNotAliasedBroadcast0 %t.2.json --compute-cost --memory --json
# RUN: json_facts %t.2.json | filecheck %s --check-prefix=ALIAS2 --match-full-lines

# ALIAS0: $.functions[0].calls[0].memory.operands length = 2
# ALIAS0: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS0: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS0: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS1: $.functions[0].calls[0].memory.operands length = 2
# ALIAS1: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS1: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS1: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS2: $.functions[0].calls[0].memory.operands length = 2
# ALIAS2: $.functions[0].calls[0].memory.operands[0].read = 16384
# ALIAS2: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS2: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS2: $.functions[0].calls[0].memory.operands[1].write = 16384
# ALIAS2: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS2: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS2: $.functions[0].function_records.memory.lifetimes[1].binding = "result"

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 2),))
class TestBroadcastToPlainAliases0:
    cta = Mesh((Topology('cta', 2),), layout=(2,))

    @func
    def run(x0: Tensor[(64, 64), 'f32', ShardLayout(layout=Layout((64, 64), (64, 1)), attrs=(B(),), mesh=cta), 'smem']):
        result = tf.reshard(x0, layout=Layout((64, 64), (64, 1)), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 2),))
class TestPartialAliasStatesBefore0After000:
    cta = Mesh((Topology('cta', 2),), layout=(2,))

    @func
    def run(x0: Tensor[(64, 64), 'f32', ShardLayout(layout=Layout((64, 64), (64, 1)), attrs=(P('sum'),), mesh=cta), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((64, 64), (64, 1)), attrs=(P('sum'),), mesh=Mesh((Topology('cta', 2),), layout=(2,))), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 2),))
class TestPartialToBroadcastNotAliasedBroadcast0:
    cta = Mesh((Topology('cta', 2),), layout=(2,))

    @func
    def run(x0: Tensor[(64, 64), 'f32', ShardLayout(layout=Layout((64, 64), (64, 1)), attrs=(P('sum'),), mesh=cta), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((64, 64), (64, 1)), attrs=(B(),), mesh=Mesh((Topology('cta', 2),), layout=(2,))), storage='smem')
        return result
