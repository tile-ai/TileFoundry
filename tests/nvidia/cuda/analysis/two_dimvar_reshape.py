# RUN: analyze %s:TwoDimVarReshape.squeeze --dim C=128 --dim T=128 --cli-source %s:TwoDimVarReshape.squeeze | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 65536,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

from tilefoundry import func, module
from tilefoundry.dsl import DimVar, Tensor, Topology, tf
from tilefoundry_nvidia import cuda

T = DimVar("T", 1, 4096)
C = DimVar("C", 1, 4096)

@module(entry="squeeze", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class TwoDimVarReshape:
    @func
    def squeeze(x: Tensor[(1, T, 1, C), "f32"]) -> Tensor[(T, C), "f32"]:
        return tf.reshape(x, (T, C))
