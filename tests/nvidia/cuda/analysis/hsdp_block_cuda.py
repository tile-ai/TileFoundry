# RUN: analyze %s:HsdpBlock --cli-source %s:HsdpBlock | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 13568
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""The hsdp block program of the core fixtures, declared for a 4-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.hsdp_block import HsdpBlock
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

HsdpBlock = replace(
    HsdpBlock,
    target=cuda.Target("nvidia.h200_sxm", device_count=4),
    topologies=(*HsdpBlock.topologies, Topology("cta", 1)),
)
