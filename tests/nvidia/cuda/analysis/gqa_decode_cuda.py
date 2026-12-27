# RUN: analyze %s:GqaOnline._ctx_combine --cli-source %s:GqaOnline._ctx_combine | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:GqaOnline._ctx_partials --dim ctx_len=128 --cli-source %s:GqaOnline._ctx_partials | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:GqaOnline.gqa_online_attend --dim ctx_len=128 --cli-source %s:GqaOnline.gqa_online_attend | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: allocation_over_bound = []
# CASE0: functions[0].function_records.memory.peaks length = 1
# CASE0: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: functions[0].function_records.memory.peaks[0].peak_bytes = 291968

# CASE1: allocation_over_bound = []
# CASE1: functions[0].function_records.memory.peaks length = 1
# CASE1: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: functions[0].function_records.memory.peaks[0].peak_bytes = 4483072

# CASE2: allocation_over_bound = []
# CASE2: functions[0].function_records.memory.peaks length = 2
# CASE2: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: functions[0].function_records.memory.peaks[0].peak_bytes = 282688
# CASE2: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2: functions[0].function_records.memory.peaks[1].peak_bytes = 0

"""The GQA decode Module of the core fixtures, declared for a CUDA target."""

from dataclasses import replace

from tests.core.fixtures.placed.gqa_decode import GqaOnline
from tilefoundry_nvidia import cuda

GqaOnline = replace(GqaOnline, target=cuda.Target("nvidia.h200_sxm"))
