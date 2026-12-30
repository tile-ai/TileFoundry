# RUN: roundtrip %s:KvCacheAppend
# RUN: tilefoundry analyze %s:KvCacheAppend %t.kv.json --compute-cost --memory --topology cta --json
# RUN: json_facts %t.kv.json | filecheck %s --check-prefix=KV --match-full-lines

# KV: $.functions[0].calls[2]["compute-cost"].flops = {}
# KV: $.functions[0].calls[2].memory.operands length = 5
# KV: $.functions[0].calls[2].memory.operands[0].read = 0
# KV: $.functions[0].calls[2].memory.operands[0].write = 0
# KV: $.functions[0].calls[2].memory.operands[1].read = 4
# KV: $.functions[0].calls[2].memory.operands[1].write = 0
# KV: $.functions[0].calls[2].memory.operands[2].read = 4
# KV: $.functions[0].calls[2].memory.operands[2].write = 0
# KV: $.functions[0].calls[2].memory.operands[3].read = 128
# KV: $.functions[0].calls[2].memory.operands[3].write = 0
# KV: $.functions[0].calls[2].memory.operands[4].read = 0
# KV: $.functions[0].calls[2].memory.operands[4].write = 128
# KV: $.functions[0].calls[2].memory.traffic.gmem.logical.read = 136
# KV: $.functions[0].calls[2].memory.traffic.gmem.logical.write = 128
# KV: $.functions[0].calls[2].memory.traffic.gmem.per_unit length = 1
# KV: $.functions[0].calls[2].memory.traffic.gmem.per_unit[0].read = 72
# KV: $.functions[0].calls[2].memory.traffic.gmem.per_unit[0].write = 64
# KV: $.functions[0].calls[2].memory.traffic.gmem.total.read = 144
# KV: $.functions[0].calls[2].memory.traffic.gmem.total.write = 128
# KV: $.topology = "cta"

# RUN: tilefoundry analyze %s:CacheLen1024 %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=COST0 --match-full-lines
# RUN: tilefoundry analyze %s:CacheLen16 %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=COST1 --match-full-lines

# COST0: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST0: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST0: $.functions[0].calls[0].memory.operands length = 5
# COST0: $.functions[0].calls[0].memory.operands[0].read = 0
# COST0: $.functions[0].calls[0].memory.operands[0].write = 0
# COST0: $.functions[0].calls[0].memory.operands[1].read = 4
# COST0: $.functions[0].calls[0].memory.operands[1].write = 0
# COST0: $.functions[0].calls[0].memory.operands[2].read = 4
# COST0: $.functions[0].calls[0].memory.operands[2].write = 0
# COST0: $.functions[0].calls[0].memory.operands[3].read = 128
# COST0: $.functions[0].calls[0].memory.operands[3].write = 0
# COST0: $.functions[0].calls[0].memory.operands[4].read = 0
# COST0: $.functions[0].calls[0].memory.operands[4].write = 128
# COST0: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 136
# COST0: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 128
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 136
# COST0: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 128
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.read = 136
# COST0: $.functions[0].calls[0].memory.traffic.gmem.total.write = 128
# COST1: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST1: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST1: $.functions[0].calls[0].memory.operands length = 5
# COST1: $.functions[0].calls[0].memory.operands[0].read = 0
# COST1: $.functions[0].calls[0].memory.operands[0].write = 0
# COST1: $.functions[0].calls[0].memory.operands[1].read = 4
# COST1: $.functions[0].calls[0].memory.operands[1].write = 0
# COST1: $.functions[0].calls[0].memory.operands[2].read = 4
# COST1: $.functions[0].calls[0].memory.operands[2].write = 0
# COST1: $.functions[0].calls[0].memory.operands[3].read = 128
# COST1: $.functions[0].calls[0].memory.operands[3].write = 0
# COST1: $.functions[0].calls[0].memory.operands[4].read = 0
# COST1: $.functions[0].calls[0].memory.operands[4].write = 128
# COST1: $.functions[0].calls[0].memory.traffic keys = ["gmem"]
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.read = 136
# COST1: $.functions[0].calls[0].memory.traffic.gmem.logical.write = 128
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit length = 1
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 136
# COST1: $.functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 128
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.read = 136
# COST1: $.functions[0].calls[0].memory.traffic.gmem.total.write = 128

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class CacheLen1024:

    @func
    def run(x0: Tensor[(2, 1024, 4, 8), 'bf16'], x1: Tensor[(1,), 'i32'], x2: Tensor[(1,), 'i32'], x3: Tensor[(2, 4, 4, 8), 'bf16']):
        result = tf.cache_update(x0, x1, x2, x3)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class CacheLen16:

    @func
    def run(x0: Tensor[(2, 16, 4, 8), 'bf16'], x1: Tensor[(1,), 'i32'], x2: Tensor[(1,), 'i32'], x3: Tensor[(2, 4, 4, 8), 'bf16']):
        result = tf.cache_update(x0, x1, x2, x3)
        return result


_CACHE_SHAPE = (2, 64, 4, 8)


_NEW_SHAPE = (2, 4, 4, 8)


_CTA = Topology('cta', 2)


@module(entry='append', target=cuda.Target('nvidia.h200_sxm'), topologies=(_CTA,))
class KvCacheAppend:

    @func
    def append(cache: Tensor[_CACHE_SHAPE, 'bf16'], cur_pos: Tensor[(1,), 'i32'], s: Tensor[(1,), 'i32'], new: Tensor[_NEW_SHAPE, 'bf16']):
        with Mesh(('cta',), layout=(2,), names=('tile',)) as cta:
            local_cache = tf.reshard(cache, (2 @ cta.tile, 64, 4, 8), 'gmem')
            local_new = tf.reshard(new, (2 @ cta.tile, 4, 4, 8), 'gmem')
            return tf.cache_update(local_cache, cur_pos, s, local_new)
