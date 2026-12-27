# RUN: analyze %s:TwoDimVarReshape.squeeze --dim C=128 --dim T=128 --cli-source %s:TwoDimVarReshape.squeeze | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 65536
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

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
