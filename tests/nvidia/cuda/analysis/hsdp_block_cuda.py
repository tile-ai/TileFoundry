# RUN: analyze %s:HsdpBlock --cli-source %s:HsdpBlock | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 13568,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 0,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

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
