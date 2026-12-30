# RUN: roundtrip %s:_LocalProgram.main
# RUN: tilefoundry analyze %s:_LocalProgram.main %t.main.json --compute-cost --memory --json
# RUN: json_facts %t.main.json | filecheck %s --check-prefix=STATIC --match-full-lines
# RUN: json_facts %t.main.json --key /source | filecheck %s --check-prefix=STATIC-TYPE
# RUN: tilefoundry analyze %s:_LocalProgram.symbolic %t.symbolic.json --compute-cost --memory --json --topology thread --dim n=12
# RUN: json_facts %t.symbolic.json | filecheck %s --check-prefix=SYMBOLIC --match-full-lines
# RUN: json_facts %t.symbolic.json --key /source | filecheck %s --check-prefix=SYMBOLIC-TYPE

# STATIC: $.functions[0].calls[1]["compute-cost"].flops = {}
# STATIC: $.functions[0].calls[1]["compute-cost"].other_ops = {}
# STATIC: $.functions[0].calls[1]["compute-cost"].topologies[0] = "cta"
# STATIC: $.functions[0].calls[1]["compute-cost"].topologies[1] = "thread"
# STATIC: $.functions[0].calls[1].memory.operands length = 2
# STATIC: $.functions[0].calls[1].memory.operands[0].read = 0
# STATIC: $.functions[0].calls[1].memory.operands[0].write = 0
# STATIC: $.functions[0].calls[1].memory.operands[1].read = 0
# STATIC: $.functions[0].calls[1].memory.operands[1].write = 0
# STATIC: $.functions[0].calls[1].memory.topologies[0] = "cta"
# STATIC: $.functions[0].calls[1].memory.topologies[1] = "thread"
# STATIC: $.functions[0].calls[1].memory.traffic = {}
# STATIC: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# STATIC: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32
# STATIC: $.topology = "cta"
# STATIC-TYPE: tf.local({{.*}})  # Tensor[(2,), "f32", (2,) @ {thread.lane @ V()}, "rmem"]
# SYMBOLIC: $.functions[0].calls[0]["compute-cost"].flops = {}
# SYMBOLIC: $.functions[0].calls[0]["compute-cost"].other_ops = {}
# SYMBOLIC: $.functions[0].calls[0]["compute-cost"].topologies[0] = "cta"
# SYMBOLIC: $.functions[0].calls[0]["compute-cost"].topologies[1] = "thread"
# SYMBOLIC: $.functions[0].calls[0].memory.operands length = 2
# SYMBOLIC: $.functions[0].calls[0].memory.operands[0].read = 0
# SYMBOLIC: $.functions[0].calls[0].memory.operands[0].write = 0
# SYMBOLIC: $.functions[0].calls[0].memory.operands[1].read = 0
# SYMBOLIC: $.functions[0].calls[0].memory.operands[1].write = 0
# SYMBOLIC: $.functions[0].calls[0].memory.topologies[0] = "cta"
# SYMBOLIC: $.functions[0].calls[0].memory.topologies[1] = "thread"
# SYMBOLIC: $.functions[0].calls[0].memory.traffic = {}
# SYMBOLIC: $.topology = "thread"
# SYMBOLIC-TYPE: tf.local({{.*}})  # Tensor[(3,), "f32", ShardLayout( layout=Layout((3,), (1,)), attrs=(V(),), mesh={{[a-z_][a-z0-9_]*}}, ), "rmem"]

"""A local view of a thread-sharded tensor, with a static and a symbolic extent."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_N = DimVar("n", 1, 128)


@module(
    entry="main",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class _LocalProgram:
    @func
    def main(source: Tensor[(8,), "f32"]):
        with Mesh(("thread",), layout=(4,), names=("lane",)) as thread:
            sharded = tf.reshard(source, (8 @ thread.lane,), "rmem")
            return tf.local(sharded)

    @func
    def symbolic(source: Tensor[(_N,), "f32", ShardLayout(Layout((_N,), (1,)), (Split(0),), Mesh((Topology("thread", 4),), Layout((4,), (1,)))), "rmem"]):
        return tf.local(source)
