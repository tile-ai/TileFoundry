# RUN: analyze %s:ReduceScatter --cli-source %s:ReduceScatter | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:ReduceScatter --topology gpu | filecheck %s --check-prefix=GPU --match-full-lines

# GPU: functions[0].calls[0].performance.timeline.end_ns = 510
# GPU-NEXT: functions[0].calls[0].performance.timeline.start_ns = 0
# GPU: functions[0].calls[0].roofline.communication_ns = 510


# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 294912
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""One ReduceScatter over the NVLink of eight GPUs."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=8)
gpu = Topology("gpu", 8)


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class ReduceScatter:
    mesh = Mesh((gpu,), Layout((8,)), ("g",))

    @func
    def run(x: Tensor[(1024, 128), "bf16", ShardLayout(Layout((1024, 128), (128, 1)), (Partial("sum"),), mesh), "gmem"]):
        with mesh:
            return tf.reshard(x, ShardLayout(Layout((8, 128, 128), (0, 128, 1)), (Split(0),), mesh), "gmem")
