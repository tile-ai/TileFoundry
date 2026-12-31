# RUN: tilefoundry autodiff %s:TensorParallel %t.py --wrt x,wq
# RUN: roundtrip %t.py:TensorParallelForward
# RUN: tilefoundry analyze %t.py:TensorParallelBackward %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %t.py:TensorParallelForward %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:TensorParallel %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: $.functions[0].calls[23].memory.communication.gpu.logical.read = 512
# CASE0: $.functions[0].calls[23].memory.communication.gpu.logical.write = 512
# CASE0: $.functions[0].calls[23].memory.communication.gpu.per_unit[0].read = 512
# CASE0: $.functions[0].calls[23].memory.communication.gpu.per_unit[0].write = 512
# CASE0: $.functions[0].calls[23].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[23].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[23].memory.communication.gpu.total.read = 1024
# CASE0: $.functions[0].calls[23].memory.communication.gpu.total.write = 1024
# CASE0: $.functions[0].calls[23].value = "v31:{{[0-9]+}}"
# CASE0: $.functions[0].calls[69].memory.communication.gpu.logical.read = 512
# CASE0: $.functions[0].calls[69].memory.communication.gpu.logical.write = 512
# CASE0: $.functions[0].calls[69].memory.communication.gpu.per_unit[0].read = 512
# CASE0: $.functions[0].calls[69].memory.communication.gpu.per_unit[0].write = 512
# CASE0: $.functions[0].calls[69].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[69].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[69].memory.communication.gpu.total.read = 1024
# CASE0: $.functions[0].calls[69].memory.communication.gpu.total.write = 1024
# CASE0: $.functions[0].calls[69].value = "v89:{{[0-9]+}}"
# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 12704
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

# CASE1: $.functions[0].calls[18].memory.communication.gpu.logical.read = 512
# CASE1: $.functions[0].calls[18].memory.communication.gpu.logical.write = 512
# CASE1: $.functions[0].calls[18].memory.communication.gpu.per_unit[0].read = 512
# CASE1: $.functions[0].calls[18].memory.communication.gpu.per_unit[0].write = 512
# CASE1: $.functions[0].calls[18].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[18].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[18].memory.communication.gpu.total.read = 1024
# CASE1: $.functions[0].calls[18].memory.communication.gpu.total.write = 1024
# CASE1: $.functions[0].calls[18].value = "o:{{[0-9]+}}"
# CASE1: $.functions[0].calls[26].memory.communication.gpu.logical.read = 512
# CASE1: $.functions[0].calls[26].memory.communication.gpu.logical.write = 512
# CASE1: $.functions[0].calls[26].memory.communication.gpu.per_unit[0].read = 512
# CASE1: $.functions[0].calls[26].memory.communication.gpu.per_unit[0].write = 512
# CASE1: $.functions[0].calls[26].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[26].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[26].memory.communication.gpu.total.read = 1024
# CASE1: $.functions[0].calls[26].memory.communication.gpu.total.write = 1024
# CASE1: $.functions[0].calls[26].value = "d:{{[0-9]+}}"
# CASE1: $.functions[0].function_records.memory.peaks length = 2
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 10880
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

# CASE2: $.functions[0].calls[18].memory.communication.gpu.logical.read = 512
# CASE2: $.functions[0].calls[18].memory.communication.gpu.logical.write = 512
# CASE2: $.functions[0].calls[18].memory.communication.gpu.per_unit[0].read = 512
# CASE2: $.functions[0].calls[18].memory.communication.gpu.per_unit[0].write = 512
# CASE2: $.functions[0].calls[18].memory.communication.gpu.per_unit[1].read = 0
# CASE2: $.functions[0].calls[18].memory.communication.gpu.per_unit[1].write = 0
# CASE2: $.functions[0].calls[18].memory.communication.gpu.total.read = 1024
# CASE2: $.functions[0].calls[18].memory.communication.gpu.total.write = 1024
# CASE2: $.functions[0].calls[18].value = "o:{{[0-9]+}}"
# CASE2: $.functions[0].calls[26].memory.communication.gpu.logical.read = 512
# CASE2: $.functions[0].calls[26].memory.communication.gpu.logical.write = 512
# CASE2: $.functions[0].calls[26].memory.communication.gpu.per_unit[0].read = 512
# CASE2: $.functions[0].calls[26].memory.communication.gpu.per_unit[0].write = 512
# CASE2: $.functions[0].calls[26].memory.communication.gpu.per_unit[1].read = 0
# CASE2: $.functions[0].calls[26].memory.communication.gpu.per_unit[1].write = 0
# CASE2: $.functions[0].calls[26].memory.communication.gpu.total.read = 1024
# CASE2: $.functions[0].calls[26].memory.communication.gpu.total.write = 1024
# CASE2: $.functions[0].calls[26].value = "d:{{[0-9]+}}"
# CASE2: $.functions[0].function_records.memory.peaks length = 2
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 8064
# CASE2: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

"""The megatron block program of the core fixtures, declared for a 2-GPU CUDA target."""

from dataclasses import replace

from tests.core.autodiff.megatron_block import TensorParallel
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

TensorParallel = replace(
    TensorParallel,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*TensorParallel.topologies, Topology("cta", 1)),
)
