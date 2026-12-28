# RUN: tilefoundry analyze %s:HsdpBlock %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 13568
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

"""The hsdp block program of the core fixtures, declared for a 4-GPU CUDA target."""

from dataclasses import replace

from tests.core.autodiff.hsdp_block import HsdpBlock
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

HsdpBlock = replace(
    HsdpBlock,
    target=cuda.Target("nvidia.h200_sxm", device_count=4),
    topologies=(*HsdpBlock.topologies, Topology("cta", 1)),
)
