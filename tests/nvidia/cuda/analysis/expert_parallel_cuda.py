# RUN: tilefoundry autodiff %s:ExpertParallel %t.py --wrt tokens,w
# RUN: analyze %t.py:ExpertParallelBackward --dim n=4 --cli-source %t.py:ExpertParallelBackward | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %t.py:ExpertParallelForward --dim n=4 --cli-source %t.py:ExpertParallelForward | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:ExpertParallel --dim n=4 --cli-source %s:ExpertParallel | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: analyze %s:ExpertParallel --dim n=8 --cli-source %s:ExpertParallel | filecheck %s --check-prefix=CASE3 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: functions[0].calls[5].memory.communication.gpu.logical.read = 256
# CASE0: functions[0].calls[5].memory.communication.gpu.logical.write = 256
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[0].read = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[0].write = 128
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[1].read = 0
# CASE0: functions[0].calls[5].memory.communication.gpu.per_unit[1].write = 0
# CASE0: functions[0].calls[5].memory.communication.gpu.total.read = 256
# CASE0: functions[0].calls[5].memory.communication.gpu.total.write = 256
# CASE0: functions[0].calls[5].value = "v7:{{[0-9]+}}"
# CASE0: functions[0].calls[11].memory.communication.gpu.logical.read = 512
# CASE0: functions[0].calls[11].memory.communication.gpu.logical.write = 512
# CASE0: functions[0].calls[11].memory.communication.gpu.per_unit[0].read = 512
# CASE0: functions[0].calls[11].memory.communication.gpu.per_unit[0].write = 512
# CASE0: functions[0].calls[11].memory.communication.gpu.per_unit[1].read = 0
# CASE0: functions[0].calls[11].memory.communication.gpu.per_unit[1].write = 0
# CASE0: functions[0].calls[11].memory.communication.gpu.total.read = 1024
# CASE0: functions[0].calls[11].memory.communication.gpu.total.write = 1024
# CASE0: functions[0].calls[11].value = "v14:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 3104
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: functions[0].calls[1].memory.communication.gpu.logical.read = 256
# CASE1: functions[0].calls[1].memory.communication.gpu.logical.write = 256
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE1: functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE1: functions[0].calls[1].memory.communication.gpu.total.read = 256
# CASE1: functions[0].calls[1].memory.communication.gpu.total.write = 256
# CASE1: functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE1: functions[0].calls[3].memory.communication.gpu.logical.read = 512
# CASE1: functions[0].calls[3].memory.communication.gpu.logical.write = 512
# CASE1: functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 256
# CASE1: functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 256
# CASE1: functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE1: functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE1: functions[0].calls[3].memory.communication.gpu.total.read = 512
# CASE1: functions[0].calls[3].memory.communication.gpu.total.write = 512
# CASE1: functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 2080
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: functions[0].calls[1].memory.communication.gpu.logical.read = 256
# CASE2: functions[0].calls[1].memory.communication.gpu.logical.write = 256
# CASE2: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE2: functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE2: functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE2: functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE2: functions[0].calls[1].memory.communication.gpu.total.read = 256
# CASE2: functions[0].calls[1].memory.communication.gpu.total.write = 256
# CASE2: functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE2: functions[0].calls[3].memory.communication.gpu.logical.read = 512
# CASE2: functions[0].calls[3].memory.communication.gpu.logical.write = 512
# CASE2: functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 256
# CASE2: functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 256
# CASE2: functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE2: functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE2: functions[0].calls[3].memory.communication.gpu.total.read = 512
# CASE2: functions[0].calls[3].memory.communication.gpu.total.write = 512
# CASE2: functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1824
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3: allocation_over_bound = []
# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3: functions[0].calls[1].memory.communication.gpu.logical.read = 512
# CASE3: functions[0].calls[1].memory.communication.gpu.logical.write = 512
# CASE3: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 256
# CASE3: functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 256
# CASE3: functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE3: functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE3: functions[0].calls[1].memory.communication.gpu.total.read = 512
# CASE3: functions[0].calls[1].memory.communication.gpu.total.write = 512
# CASE3: functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE3: functions[0].calls[3].memory.communication.gpu.logical.read = 1024
# CASE3: functions[0].calls[3].memory.communication.gpu.logical.write = 1024
# CASE3: functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 512
# CASE3: functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 512
# CASE3: functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE3: functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE3: functions[0].calls[3].memory.communication.gpu.total.read = 1024
# CASE3: functions[0].calls[3].memory.communication.gpu.total.write = 1024
# CASE3: functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE3: functions[0].function_records.memory.errors = []
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE3: functions[0].function_records.memory.peaks[0].capacity_bytes = 141000000000
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 2880
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = 832
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}

"""The expert-parallel program of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.expert_parallel import ExpertParallel
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

ExpertParallel = replace(
    ExpertParallel,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*ExpertParallel.topologies, Topology("cta", 1)),
)
