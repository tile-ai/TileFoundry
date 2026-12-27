# RUN: tilefoundry autodiff %s:Pipeline %t.py --wrt x,w0,w1
# RUN: analyze %t.py:PipelineBackward --cli-source %t.py:PipelineBackward | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %t.py:PipelineForward --cli-source %t.py:PipelineForward | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:Pipeline --cli-source %s:Pipeline | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: functions[0].calls[5].memory.communication.gpu.logical.read = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.logical.write = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[0].read = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[0].write = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[1].read = 0
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[1].write = 0
# CASE0: functions[0].calls[5].memory.communication.gpu.total.read = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.total.write = 128
# CASE0: functions[0].calls[5].value = "grad:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 896
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: functions[0].calls[1].memory.communication.gpu.logical.read = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.logical.write = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE1: functions[0].calls[1].memory.communication.gpu.total.read = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.total.write = 128
# CASE1: functions[0].calls[1].value = "moved:{{[0-9]+}}"
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2-NOT: functions[0].calls[1].memory.communication{{.*}}
# CASE2: functions[0].calls[1].memory.communication.gpu.logical.read = 128
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.logical.write = 128
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.total.read = 128
# CASE2-NEXT: functions[0].calls[1].memory.communication.gpu.total.write = 128
# CASE2-NOT: functions[0].calls[1].memory.communication{{.*}}
# CASE2-NOT: functions[0].calls[1].memory.traffic{{.*}}
# CASE2: functions[0].calls[1].memory.traffic.gmem.logical.read = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.write = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[1].read = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[1].write = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.total.read = 128
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.total.write = 128
# CASE2-NOT: functions[0].calls[1].memory.traffic{{.*}}
# CASE2: functions[0].calls[1].value = "moved:{{[0-9]+}}"
# CASE2: functions[0].calls[2].memory.footprint.buffers.moved.gmem.logical = 128
# CASE2: functions[0].calls[2].memory.footprint.buffers.moved.gmem.per_unit = []
# CASE2: functions[0].calls[2].memory.footprint.buffers.moved.gmem.total = 128
# CASE2: functions[0].calls[2].memory.footprint.buffers.v3.gmem.logical = 128
# CASE2: functions[0].calls[2].memory.footprint.buffers.v3.gmem.per_unit = []
# CASE2: functions[0].calls[2].memory.footprint.buffers.v3.gmem.total = 128
# CASE2: functions[0].calls[2].memory.footprint.buffers.w1.gmem.logical = 256
# CASE2: functions[0].calls[2].memory.footprint.buffers.w1.gmem.per_unit = []
# CASE2: functions[0].calls[2].memory.footprint.buffers.w1.gmem.total = 256
# CASE2: functions[0].calls[2].value = "{{v[0-9]+}}:{{[0-9]+}}"
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = 384
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2-NOT: functions[0].meshes{{.*}}
# CASE2: functions[0].meshes[0].memory.advisories = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.communication = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.errors = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.footprint = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.lifetimes = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.peaks[0].memory_level = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.peaks[0].peak_bytes = 512
# CASE2-NEXT: functions[0].meshes[0].memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.reuse_windows = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.solver_status = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.topologies[1] = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].memory.traffic = {{.*}}
# CASE2-NEXT: functions[0].meshes[0].value = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.advisories = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.communication = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.errors = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.footprint = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.lifetimes = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.peaks[0].memory_level = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.peaks[0].peak_bytes = 512
# CASE2-NEXT: functions[0].meshes[1].memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.reuse_windows = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.solver_status = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.topologies[1] = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].memory.traffic = {{.*}}
# CASE2-NEXT: functions[0].meshes[1].value = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.advisories = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.communication = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.errors = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.footprint = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.lifetimes = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.peaks[0].memory_level = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.peaks[0].peak_bytes = 512
# CASE2-NEXT: functions[0].meshes[2].memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.reuse_windows = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.solver_status = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.topologies[1] = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].memory.traffic = {{.*}}
# CASE2-NEXT: functions[0].meshes[2].value = {{.*}}
# CASE2-NOT: functions[0].meshes{{.*}}

"""The two-stage pipeline of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.pipeline import Pipeline
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

Pipeline = replace(
    Pipeline,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*Pipeline.topologies, Topology("cta", 1)),
)
