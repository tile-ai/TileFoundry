# RUN: roundtrip %s:ContextTree | filecheck %s

# CHECK: @module(entry="step")
# CHECK-NEXT: class inherits:
# CHECK: @module(entry="step", topologies=(Topology("thread", 32),))
# CHECK-NEXT: class replaces:
# CHECK: @module(topologies=())
# CHECK-NEXT: class topology_free:
# CHECK: @module()
# CHECK-NEXT: class nominates_nothing:
# CHECK: entry="forward",
# CHECK-NEXT: target=cuda.Target("nvidia.h200_sxm"),
# CHECK-NEXT: topologies=(Topology("cta", 132), Topology("warp", 4),),
# CHECK-NEXT: )
# CHECK-NEXT: class ContextTree:
# CHECK: def spare(
# CHECK: def forward(

from tests.nvidia.cuda.dsl.Inputs.module_context import ContextTree as ContextTree
