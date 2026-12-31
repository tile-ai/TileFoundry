# RUN: roundtrip %s:Pipeline
# RUN: tilefoundry autodiff %s:Pipeline %t.py --wrt x,w0,w1
# RUN: tilefoundry analyze %t.py:PipelineBackward %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %t.py:PipelineForward %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:Pipeline %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: $.functions[0].calls[5].memory.communication.gpu.logical.read = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.logical.write = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[0].read = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[0].write = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[5].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[5].memory.communication.gpu.total.read = 128
# CASE0: $.functions[0].calls[5].memory.communication.gpu.total.write = 128
# CASE0: $.functions[0].calls[5].value = "grad:{{[0-9]+}}"
# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 896

# CASE1: $.functions[0].calls[1].memory.communication.gpu.logical.read = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.logical.write = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[1].memory.communication.gpu.total.read = 128
# CASE1: $.functions[0].calls[1].memory.communication.gpu.total.write = 128
# CASE1: $.functions[0].calls[1].value = "moved:{{[0-9]+}}"
# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512

# CASE2: $.functions[0].calls[0].memory.offsets length = 1
# CASE2: $.functions[0].calls[0].memory.offsets[0] = 384
# CASE2: $.functions[0].calls[1].memory.communication keys = ["gpu"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu keys = ["logical", "per_unit", "total"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu.logical keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu.logical.read = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.logical.write = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit length = 2
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[0] keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[0].write = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[1] keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].read = 0
# CASE2: $.functions[0].calls[1].memory.communication.gpu.per_unit[1].write = 0
# CASE2: $.functions[0].calls[1].memory.communication.gpu.total keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.communication.gpu.total.read = 128
# CASE2: $.functions[0].calls[1].memory.communication.gpu.total.write = 128
# CASE2: $.functions[0].calls[1].memory.offsets length = 1
# CASE2: $.functions[0].calls[1].memory.offsets[0] = 384
# CASE2: $.functions[0].calls[1].memory.traffic keys = ["gmem"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem keys = ["logical", "per_unit", "total"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.logical keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.logical.read = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.logical.write = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit length = 2
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[0] keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[1] keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[1].read = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.per_unit[1].write = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.total keys = ["read", "write"]
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.total.read = 128
# CASE2: $.functions[0].calls[1].memory.traffic.gmem.total.write = 128
# CASE2: $.functions[0].calls[1].value = "moved:{{[0-9]+}}"
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.moved.gmem.logical = 128
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.moved.gmem.per_unit = []
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.moved.gmem.total = 128
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.v3.gmem.logical = 128
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.v3.gmem.per_unit = []
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.v3.gmem.total = 128
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.w1.gmem.logical = 256
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.w1.gmem.per_unit = []
# CASE2: $.functions[0].calls[2].memory.footprint.buffers.w1.gmem.total = 256
# CASE2: $.functions[0].calls[2].value = "{{v[0-9]+}}:{{[0-9]+}}"
# CASE2: $.functions[0].function_records.memory.peaks length = 1
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE2: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 384
# CASE2: $.functions[0].meshes length = 3
# CASE2: $.functions[0].meshes[0].memory.peaks length = 1
# CASE2: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 512
# CASE2: $.functions[0].meshes[1].memory.peaks length = 1
# CASE2: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 512
# CASE2: $.functions[0].meshes[2].memory.peaks length = 1
# CASE2: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 512

"""The two-stage pipeline of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.autodiff.pipeline import Pipeline
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

Pipeline = replace(
    Pipeline,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*Pipeline.topologies, Topology("cta", 1)),
)
