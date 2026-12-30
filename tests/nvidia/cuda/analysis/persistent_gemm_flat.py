# TRIPS: $.functions[0].calls[2].performance.timeline.trips = 30
# TRIPS: $.functions[0].calls[7].performance.timeline.trips = 128

# RUN: roundtrip %s:PersistentGemmFlat.gemm
# RUN: tilefoundry analyze %s:PersistentGemmFlat.gemm %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=TRIPS --match-full-lines
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: json_facts %t.analysis1.json --key /source | filecheck %s --check-prefix=CASE0_SOURCE
# CASE0_SOURCE: for t in range(cta.i, 3960, 132):
# CASE0_SOURCE: for ki in tf.tile(4096, 32):
# CASE0_SOURCE: tf.insert_slice(out, {{[a-z_][a-z0-9_]*}}, (mi, ni))

# CASE0: $.functions[0].calls[14].memory.footprint.buffers.out_2.gmem.logical = 2162688
# CASE0: $.functions[0].calls[14].memory.footprint.buffers.out_2.gmem.per_unit = []
# CASE0: $.functions[0].calls[14].memory.footprint.buffers.out_2.gmem.total = 2162688
# CASE0: $.functions[0].calls[14].memory.footprint.buffers.v20.gmem.logical = 16384
# CASE0: $.functions[0].calls[14].memory.footprint.buffers.v20.gmem.per_unit = []
# CASE0: $.functions[0].calls[14].memory.footprint.buffers.v20.gmem.total = 16384
# CASE0: $.functions[0].calls[14].memory.footprint.precision = "exact"
# CASE0: $.functions[0].calls[14].value = "out_2:{{[0-9]+}}"
# CASE0: $.functions[0].function_records.memory.footprint.buffers keys = ["a", "b", "out_2", "v20"]
# CASE0: $.functions[0].function_records.memory.footprint.buffers.a.gmem.logical = 8192
# CASE0: $.functions[0].function_records.memory.footprint.buffers.a.gmem.total = 31457280
# CASE0: $.functions[0].function_records.memory.footprint.buffers.b.gmem.logical = 270336
# CASE0: $.functions[0].function_records.memory.footprint.buffers.b.gmem.total = 1038090240
# CASE0: $.functions[0].function_records.memory.footprint.buffers.out_2.gmem.logical = 2162688
# CASE0: $.functions[0].function_records.memory.footprint.buffers.out_2.gmem.total = 64880640
# CASE0: $.functions[0].function_records.memory.footprint.buffers.v20.gmem.logical = 32768
# CASE0: $.functions[0].function_records.memory.footprint.buffers.v20.gmem.total = 983040
# CASE0: $.functions[0].function_records.memory.footprint.precision = "exact"
# CASE0: $.functions[0].function_records.memory.peaks length = 3
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 130940928
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32768
# CASE0: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[2].peak_bytes = 8192

from tests.nvidia.cuda.analysis.Inputs.persistent_gemm_flat import (
    PersistentGemmFlat as PersistentGemmFlat,
)
