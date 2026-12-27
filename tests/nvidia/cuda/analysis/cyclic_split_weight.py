# RUN: analyze %s:CyclicSplitWeight.read --cli-source %s:CyclicSplitWeight.read | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:MeshOrderWeight.read --cli-source %s:MeshOrderWeight.read | filecheck %s --check-prefix=CASE1

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 8,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 4,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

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
