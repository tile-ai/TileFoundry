# RUN: roundtrip %s:PartialReshard
# RUN: tilefoundry analyze %s:PartialReshard %t.R1S1.json --memory --dim replicas=1 --dim shards=1 --json
# RUN: json_facts %t.R1S1.json | filecheck %s --match-full-lines --check-prefix=R1S1
# RUN: tilefoundry analyze %s:PartialReshard %t.R2S1.json --memory --dim replicas=2 --dim shards=1 --json
# RUN: json_facts %t.R2S1.json | filecheck %s --match-full-lines --check-prefix=R2S1
# RUN: tilefoundry analyze %s:PartialReshard %t.R4S1.json --memory --dim replicas=4 --dim shards=1 --json
# RUN: json_facts %t.R4S1.json | filecheck %s --match-full-lines --check-prefix=R4S1
# RUN: tilefoundry analyze %s:PartialReshard %t.R1S2.json --memory --dim replicas=1 --dim shards=2 --json
# RUN: json_facts %t.R1S2.json | filecheck %s --match-full-lines --check-prefix=R1S2
# RUN: tilefoundry analyze %s:PartialReshard %t.R2S2.json --memory --dim replicas=2 --dim shards=2 --json
# RUN: json_facts %t.R2S2.json | filecheck %s --match-full-lines --check-prefix=R2S2
# RUN: tilefoundry analyze %s:PartialReshard %t.R4S4.json --memory --dim replicas=4 --dim shards=4 --json
# RUN: json_facts %t.R4S4.json | filecheck %s --match-full-lines --check-prefix=R4S4

# R1S1: $.functions[0].calls[0].memory.communication = {}
# R1S1: $.functions[0].calls[1].memory.communication = {}

# R2S1: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 256
# R2S1: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].write = 256
# R2S1: $.functions[0].calls[0].memory.communication.gpu.total.read = 512
# R2S1: $.functions[0].calls[0].memory.communication.gpu.total.write = 512
# R2S1: $.functions[0].calls[1].memory.communication = {}

# R4S1: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 384
# R4S1: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].write = 384
# R4S1: $.functions[0].calls[0].memory.communication.gpu.total.read = 1536
# R4S1: $.functions[0].calls[0].memory.communication.gpu.total.write = 1536
# R4S1: $.functions[0].calls[1].memory.communication = {}

# R1S2: $.functions[0].calls[0].memory.communication = {}
# R1S2: $.functions[0].calls[1].memory.communication = {}

# R2S2: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 256
# R2S2: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].write = 256
# R2S2: $.functions[0].calls[0].memory.communication.gpu.total.read = 1024
# R2S2: $.functions[0].calls[0].memory.communication.gpu.total.write = 1024
# R2S2: $.functions[0].calls[1].memory.communication = {}

# R4S4: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 384
# R4S4: $.functions[0].calls[0].memory.communication.gpu.per_unit[0].write = 384
# R4S4: $.functions[0].calls[0].memory.communication.gpu.total.read = 6144
# R4S4: $.functions[0].calls[0].memory.communication.gpu.total.write = 6144
# R4S4: $.functions[0].calls[1].memory.communication = {}

"""Complete replicated partials while retaining an independent tensor split."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

REPLICAS = DimVar("replicas", 1, 4)
SHARDS = DimVar("shards", 1, 4)
GPU = Topology("gpu", REPLICAS * SHARDS)
MESH = Mesh((GPU,), Layout((REPLICAS, SHARDS), (SHARDS, 1)), ("replica", "shard"))
LOCAL = Layout(((SHARDS, 8), 8), ((0, 8), 1))
PARTIAL = ShardLayout(LOCAL, (Partial("sum"), Split(0)), MESH)


@module(
    entry="complete",
    target=cuda.Target("nvidia.h200_sxm", device_count=16),
    topologies=(GPU, Topology("cta", 1)),
)
class PartialReshard:
    @func
    def complete(x: Tensor[(SHARDS * 8, 8), "f32", PARTIAL]):
        with Mesh(("gpu",), (REPLICAS, SHARDS), names=("replica", "shard")) as mesh:
            completed = tf.reshard(x, (SHARDS * 8 @ mesh.shard, 8), "gmem")
            unchanged = tf.reshard(
                x, (SHARDS * 8 @ mesh.shard, 8) @ {mesh.replica @ P("sum")}, "gmem"
            )
            return completed, unchanged
