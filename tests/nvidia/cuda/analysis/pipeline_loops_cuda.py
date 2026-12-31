# RUN: roundtrip %s:OneLoop
# RUN: tilefoundry analyze %s:OneLoop %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:TwoLoops %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0: $.functions[0].calls[4].memory.communication keys = ["gpu"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu keys = ["logical", "per_unit", "total"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu.logical keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu.logical.read = 128
# CASE0: $.functions[0].calls[4].memory.communication.gpu.logical.write = 128
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit length = 2
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[0] keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[0].read = 128
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[0].write = 128
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[1] keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[1].read = 0
# CASE0: $.functions[0].calls[4].memory.communication.gpu.per_unit[1].write = 0
# CASE0: $.functions[0].calls[4].memory.communication.gpu.total keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.communication.gpu.total.read = 128
# CASE0: $.functions[0].calls[4].memory.communication.gpu.total.write = 128
# CASE0: $.functions[0].calls[4].memory.traffic keys = ["gmem"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem keys = ["logical", "per_unit", "total"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.logical keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.logical.read = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.logical.write = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit length = 2
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[0] keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[0].read = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[0].write = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[1] keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[1].read = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.per_unit[1].write = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.total keys = ["read", "write"]
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.total.read = 128
# CASE0: $.functions[0].calls[4].memory.traffic.gmem.total.write = 128
# CASE0: $.functions[0].calls[4].value = "moved:{{[0-9]+}}"
# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0: $.functions[0].meshes length = 3
# CASE0: $.functions[0].meshes[0].memory.peaks length = 1
# CASE0: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 896
# CASE0: $.functions[0].meshes[1].memory.peaks length = 1
# CASE0: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 640
# CASE0: $.functions[0].meshes[2].memory.peaks length = 1
# CASE0: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 1024

# CASE1: $.functions[0].calls[8].memory.communication keys = ["gpu"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu keys = ["logical", "per_unit", "total"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu.logical keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu.logical.read = 512
# CASE1: $.functions[0].calls[8].memory.communication.gpu.logical.write = 512
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit length = 2
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[0] keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[0].read = 512
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[0].write = 512
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[1] keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[1].read = 0
# CASE1: $.functions[0].calls[8].memory.communication.gpu.per_unit[1].write = 0
# CASE1: $.functions[0].calls[8].memory.communication.gpu.total keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.communication.gpu.total.read = 512
# CASE1: $.functions[0].calls[8].memory.communication.gpu.total.write = 512
# CASE1: $.functions[0].calls[8].memory.traffic keys = ["gmem"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem keys = ["logical", "per_unit", "total"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.logical keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.logical.read = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.logical.write = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit length = 2
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[0] keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[0].read = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[0].write = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[1] keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[1].read = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.per_unit[1].write = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.total keys = ["read", "write"]
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.total.read = 512
# CASE1: $.functions[0].calls[8].memory.traffic.gmem.total.write = 512
# CASE1: $.functions[0].function_records.memory.peaks length = 2
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1536
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE1: $.functions[0].meshes length = 3
# CASE1: $.functions[0].meshes[0].memory.peaks length = 1
# CASE1: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 1536
# CASE1: $.functions[0].meshes[1].memory.peaks length = 1
# CASE1: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 1152
# CASE1: $.functions[0].meshes[2].memory.peaks length = 1
# CASE1: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 1536

"""The two microbatch schedules of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.autodiff.Inputs.pipeline_loops import OneLoop, TwoLoops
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
