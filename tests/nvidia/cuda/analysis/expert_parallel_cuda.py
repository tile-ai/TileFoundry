# RUN: tilefoundry autodiff %s:ExpertParallel %t.py --wrt tokens,w
# RUN: roundtrip %t.py:ExpertParallelForward
# RUN: tilefoundry analyze %t.py:ExpertParallelBackward %t.analysis1.json --compute-cost --memory --roofline --performance --json --dim n=4
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %t.py:ExpertParallelForward %t.analysis2.json --compute-cost --memory --roofline --performance --json --dim n=4
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:ExpertParallel %t.analysis3.json --compute-cost --memory --roofline --performance --json --dim n=4
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: tilefoundry analyze %s:ExpertParallel %t.analysis4.json --compute-cost --memory --roofline --performance --json --dim n=8
# RUN: json_facts %t.analysis4.json | filecheck %s --check-prefix=CASE3 --match-full-lines

# CASE0: $.functions[0].calls[5].memory.communication.gpu.logical.read = 256
# CASE0: $.functions[0].calls[5].memory.communication.gpu.logical.write = 256
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[0].read = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[0].write = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[5].memory.communication.gpu.total.read = 256
# CASE0: $.functions[0].calls[5].memory.communication.gpu.total.write = 256
# CASE0: $.functions[0].calls[5].value = "v7:{{[0-9]+}}"
# CASE0: $.functions[0].calls[11].memory.communication.gpu.logical.read = 512
# CASE0: $.functions[0].calls[11].memory.communication.gpu.logical.write = 512
# CASE0: $.functions[0].calls[11].memory.communication.gpu.per_unit[0].read = 512
# CASE0: $.functions[0].calls[11].memory.communication.gpu.per_unit[0].write = 512
# CASE0: $.functions[0].calls[11].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[11].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[11].memory.communication.gpu.total.read = 1024
# CASE0: $.functions[0].calls[11].memory.communication.gpu.total.write = 1024
# CASE0: $.functions[0].calls[11].value = "v14:{{[0-9]+}}"
# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 3104

# CASE1: $.functions[0].calls[1].memory.communication.gpu.logical.read = 256
# CASE1: $.functions[0].calls[1].memory.communication.gpu.logical.write = 256
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[1].memory.communication.gpu.total.read = 256
# CASE1: $.functions[0].calls[1].memory.communication.gpu.total.write = 256
# CASE1: $.functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE1: $.functions[0].calls[3].memory.communication.gpu.logical.read = 512
# CASE1: $.functions[0].calls[3].memory.communication.gpu.logical.write = 512
# CASE1: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 256
# CASE1: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 256
# CASE1: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[3].memory.communication.gpu.total.read = 512
# CASE1: $.functions[0].calls[3].memory.communication.gpu.total.write = 512
# CASE1: $.functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 2080

# CASE2: $.functions[0].calls[1].memory.communication.gpu.logical.read = 256
# CASE2: $.functions[0].calls[1].memory.communication.gpu.logical.write = 256
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE2: $.functions[0].calls[1].memory.communication.gpu.total.read = 256
# CASE2: $.functions[0].calls[1].memory.communication.gpu.total.write = 256
# CASE2: $.functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE2: $.functions[0].calls[3].memory.communication.gpu.logical.read = 512
# CASE2: $.functions[0].calls[3].memory.communication.gpu.logical.write = 512
# CASE2: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 256
# CASE2: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 256
# CASE2: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE2: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE2: $.functions[0].calls[3].memory.communication.gpu.total.read = 512
# CASE2: $.functions[0].calls[3].memory.communication.gpu.total.write = 512
# CASE2: $.functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE2: $.functions[0].function_records.memory.peaks length = 1
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1824

# CASE3: $.functions[0].calls[1].memory.communication.gpu.logical.read = 512
# CASE3: $.functions[0].calls[1].memory.communication.gpu.logical.write = 512
# CASE3: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 256
# CASE3: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 256
# CASE3: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE3: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE3: $.functions[0].calls[1].memory.communication.gpu.total.read = 512
# CASE3: $.functions[0].calls[1].memory.communication.gpu.total.write = 512
# CASE3: $.functions[0].calls[1].value = "received:{{[0-9]+}}"
# CASE3: $.functions[0].calls[3].memory.communication.gpu.logical.read = 1024
# CASE3: $.functions[0].calls[3].memory.communication.gpu.logical.write = 1024
# CASE3: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].read = 512
# CASE3: $.functions[0].calls[3].memory.communication.gpu.per_unit[0].write = 512
# CASE3: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].read = 0
# CASE3: $.functions[0].calls[3].memory.communication.gpu.per_unit[1].write = 0
# CASE3: $.functions[0].calls[3].memory.communication.gpu.total.read = 1024
# CASE3: $.functions[0].calls[3].memory.communication.gpu.total.write = 1024
# CASE3: $.functions[0].calls[3].value = "v3:{{[0-9]+}}"
# CASE3: $.functions[0].function_records.memory.errors = []
# CASE3: $.functions[0].function_records.memory.peaks length = 1
# CASE3: $.functions[0].function_records.memory.peaks[0] keys = ["capacity_bytes", "memory_level", "peak_bytes", "persistent_bytes"]
# CASE3: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 141000000000
# CASE3: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE3: $.functions[0].function_records.memory.peaks[0].peak_bytes = 2880
# CASE3: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 832

"""The expert-parallel program of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.autodiff.expert_parallel import ExpertParallel
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

ExpertParallel = replace(
    ExpertParallel,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*ExpertParallel.topologies, Topology("cta", 1)),
)
