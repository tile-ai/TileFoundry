# RUN: roundtrip %s:WideWave
# RUN: tilefoundry analyze %s:WideWave %t.json --memory --roofline --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# CHECK: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 2048
# CHECK: $.functions[0].function_records.memory.footprint.buffers.x.gmem.total = 2048
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.read = 2048
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.write = 0

from dataclasses import replace

from tests.nvidia.cuda.analysis.hand_checked import WaveTruncation

WideWave = replace(
    WaveTruncation,
    target=type(WaveTruncation.target)(
        replace(WaveTruncation.target.device, sm_count=256), architecture=WaveTruncation.target.architecture
    ),
)
