# RUN: roundtrip %s:CyclicSplitWeight.read
# RUN: tilefoundry analyze %s:CyclicSplitWeight.read %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:MeshOrderWeight.read %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 8

# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 4

"""Weights whose local piece is not one block of the logical tensor."""
from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


def weight_module(size, layout, attrs, mesh):
    @module(entry="read", target=cuda.Target("nvidia.h200_sxm"), topologies=(*mesh.topologies, Topology("cta", 1)))
    class Weight:
        @func
        def read(weight: ConstTensor[(size,), "f32", ShardLayout(layout, attrs, mesh)]):
            return tf.reshard(weight)

    @runtime.module(Weight)
    class WeightTwin:
        @runtime.func
        def read(self, weight):
            return weight

    return Weight, WeightTwin


GPU4 = Topology("gpu", 4)
GPU32 = Topology("gpu", 32)
CyclicSplitWeight, CyclicSplitWeightTwin = weight_module(
    8, Layout((2, 4), (4, 1)), (Split(1),), Mesh((GPU4,), Layout((4,), (1,)), ("g",)),
)
MeshOrderWeight, MeshOrderWeightTwin = weight_module(
    32, Layout((4, 8), (8, 1)), (Split(1), Split(0)),
    Mesh((GPU32,), Layout((8, 4), (4, 1)), ("g", "h")),
)
