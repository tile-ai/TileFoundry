# RUN: analyze %s:OneLoop | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:TwoLoops | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].calls[4].memory.communication{{.*}}
# CASE0: functions[0].calls[4].memory.communication.gpu.logical.read = 128
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.logical.write = 128
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.per_unit[0].read = 128
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.per_unit[0].write = 128
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.per_unit[1].read = 0
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.per_unit[1].write = 0
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.total.read = 128
# CASE0-NEXT: functions[0].calls[4].memory.communication.gpu.total.write = 128
# CASE0-NOT: functions[0].calls[4].memory.communication{{.*}}
# CASE0-NOT: functions[0].calls[4].memory.traffic{{.*}}
# CASE0: functions[0].calls[4].memory.traffic.gmem.logical.read = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.logical.write = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.per_unit[0].read = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.per_unit[0].write = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.per_unit[1].read = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.per_unit[1].write = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.total.read = 128
# CASE0-NEXT: functions[0].calls[4].memory.traffic.gmem.total.write = 128
# CASE0-NOT: functions[0].calls[4].memory.traffic{{.*}}
# CASE0: functions[0].calls[4].value = "moved:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0-NOT: functions[0].meshes{{.*}}
# CASE0: functions[0].meshes[0].memory.advisories = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.communication = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.errors = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.footprint = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.lifetimes = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.peaks[0].memory_level = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.peaks[0].peak_bytes = 896
# CASE0-NEXT: functions[0].meshes[0].memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.reuse_windows = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.solver_status = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.topologies[1] = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].memory.traffic = {{.*}}
# CASE0-NEXT: functions[0].meshes[0].value = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.advisories = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.communication = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.errors = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.footprint = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.lifetimes = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.peaks[0].memory_level = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.peaks[0].peak_bytes = 640
# CASE0-NEXT: functions[0].meshes[1].memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.reuse_windows = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.solver_status = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.topologies[1] = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].memory.traffic = {{.*}}
# CASE0-NEXT: functions[0].meshes[1].value = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.advisories = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.communication = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.errors = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.footprint = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.lifetimes = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.peaks[0].memory_level = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.peaks[0].peak_bytes = 1024
# CASE0-NEXT: functions[0].meshes[2].memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.reuse_windows = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.solver_status = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.topologies[1] = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].memory.traffic = {{.*}}
# CASE0-NEXT: functions[0].meshes[2].value = {{.*}}
# CASE0-NOT: functions[0].meshes{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].calls[8].memory.communication{{.*}}
# CASE1: functions[0].calls[8].memory.communication.gpu.logical.read = 512
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.logical.write = 512
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.per_unit[0].read = 512
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.per_unit[0].write = 512
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.per_unit[1].read = 0
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.per_unit[1].write = 0
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.total.read = 512
# CASE1-NEXT: functions[0].calls[8].memory.communication.gpu.total.write = 512
# CASE1-NOT: functions[0].calls[8].memory.communication{{.*}}
# CASE1-NOT: functions[0].calls[8].memory.traffic{{.*}}
# CASE1: functions[0].calls[8].memory.traffic.gmem.logical.read = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.logical.write = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.per_unit[0].read = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.per_unit[0].write = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.per_unit[1].read = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.per_unit[1].write = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.total.read = 512
# CASE1-NEXT: functions[0].calls[8].memory.traffic.gmem.total.write = 512
# CASE1-NOT: functions[0].calls[8].memory.traffic{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1536
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1-NOT: functions[0].meshes{{.*}}
# CASE1: functions[0].meshes[0].memory.advisories = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.errors = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.footprint = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.lifetimes = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.peaks[0].memory_level = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.peaks[0].peak_bytes = 1536
# CASE1-NEXT: functions[0].meshes[0].memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.reuse_windows = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.solver_status = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.topologies[1] = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].memory.traffic = {{.*}}
# CASE1-NEXT: functions[0].meshes[0].value = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.advisories = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.errors = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.footprint = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.lifetimes = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.peaks[0].memory_level = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.peaks[0].peak_bytes = 1152
# CASE1-NEXT: functions[0].meshes[1].memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.reuse_windows = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.solver_status = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.topologies[1] = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].memory.traffic = {{.*}}
# CASE1-NEXT: functions[0].meshes[1].value = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.advisories = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.errors = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.footprint = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.lifetimes = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.peaks[0].memory_level = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.peaks[0].peak_bytes = 1536
# CASE1-NEXT: functions[0].meshes[2].memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.reuse_windows = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.solver_status = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.topologies[1] = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].memory.traffic = {{.*}}
# CASE1-NEXT: functions[0].meshes[2].value = {{.*}}
# CASE1-NOT: functions[0].meshes{{.*}}

"""The two microbatch schedules of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.pipeline_loops import OneLoop, TwoLoops
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

OneLoop, TwoLoops = (
    replace(
        module,
        target=cuda.Target("nvidia.h200_sxm", device_count=2),
        topologies=(*module.topologies, Topology("cta", 1)),
    )
    for module in (OneLoop, TwoLoops)
)
