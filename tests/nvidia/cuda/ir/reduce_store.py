# RUN: roundtrip %s:ReduceStore
# RUN: tilefoundry analyze %s:ReduceStore %t.json --compute-cost --memory --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines --check-prefix=COST
# RUN: not as_script %s:CopyFromPartial 2>&1 | filecheck %s --check-prefix=FROM
# RUN: not as_script %s:CopyIntoPartial 2>&1 | filecheck %s --check-prefix=INTO

# COST: $.functions[0].calls[0]["compute-cost"].flops = {}
# COST: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# COST: $.functions[0].calls[0].memory.operands length = 3
# COST: $.functions[0].calls[0].memory.operands[0].read = 16384
# COST: $.functions[0].calls[0].memory.operands[0].write = 0
# COST: $.functions[0].calls[0].memory.operands[1].read = 0
# COST: $.functions[0].calls[0].memory.operands[1].write = 16384
# COST: $.functions[0].calls[0].memory.operands[2].read = 0
# COST: $.functions[0].calls[0].memory.operands[2].write = 0

# FROM: {{^}}VerifyError: ScheduleOp: T.copy_async_tensor
# FROM-NEXT: src: swizzle has no matching branch for ShardLayout(
# FROM: attrs=(P("sum"),)
# INTO: {{^}}VerifyError: ScheduleOp: T.copy_async_tensor
# INTO-NEXT: dst: swizzle has no matching branch for ShardLayout(
# INTO: attrs=(P("sum"),)

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_CTA = Topology("cta", 2)
_THREAD = Topology("thread", 32)
_TARGET = cuda.Target("nvidia.h200_sxm")
_MESH = Mesh((_CTA,), layout=(2,), names=("k",))
_PARTIAL = ShardLayout(Layout((64, 64)), (P("sum"),), _MESH)


@module(entry="main", target=_TARGET, topologies=(_CTA, _THREAD))
class ReduceStore:
    @func
    def main(source: Tensor[(64, 64), "f32", _PARTIAL, "smem"], dest: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("k",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as thread:
                return tf.schedule((source, dest), op=T.copy_reduce_async_tensor())


@module(entry="main", target=_TARGET, topologies=(_CTA, _THREAD))
class CopyFromPartial:
    @func
    def main(source: Tensor[(64, 64), "f32", _PARTIAL, "smem"], dest: Tensor[(64, 64), "f32"]):
        with Mesh(("cta",), layout=(2,), names=("k",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as thread:
                return tf.schedule((source, dest), op=T.copy_async_tensor())


@module(entry="main", target=_TARGET, topologies=(_CTA, _THREAD))
class CopyIntoPartial:
    @func
    def main(source: Tensor[(64, 64), "f32"], dest: Tensor[(64, 64), "f32", _PARTIAL, "smem"]):
        with Mesh(("cta",), layout=(2,), names=("k",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as thread:
                return tf.schedule((source, dest), op=T.copy_async_tensor())
