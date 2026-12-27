# RUN: analyze %s:Weighted.scaled --cli-source %s:Weighted.scaled | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: allocation_over_bound = []
# CASE0: functions[0].function_records.memory.peaks length = 2
# CASE0: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: functions[0].function_records.memory.peaks[0].peak_bytes = 1348
# CASE0: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: functions[0].function_records.memory.peaks[1].peak_bytes = 8

"""The placed weighted product of the core fixtures, declared for a CUDA target."""

from dataclasses import replace

from tests.core.fixtures.placed.weighted_twin import Weighted
from tilefoundry_nvidia import cuda

Weighted = replace(Weighted, target=cuda.Target("nvidia.h200_sxm"))
