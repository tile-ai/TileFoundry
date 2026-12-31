# RUN: tilefoundry analyze %s:ScalarCeildivGate %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:ScalarCeildivGate %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 32
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 32
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:ScalarCeildivGate %t.lowered.py
# RUN: roundtrip %t.lowered.py

"""Round-trip a scalar ceildiv whose numerator is a mesh coordinate."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

NB = 2


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 4), Topology("thread", 1)))
class ScalarCeildivGate:
    @func
    def gemm(x: Tensor[(64,), "f32"]) -> Tensor[(8,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(4,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                gate = ceildiv(cta.b, NB)
                return tf.schedule((x[gate:gate + 8], tf.empty(Tensor[(8,), "f32", (8,) @ {cta.b @ V()}, "rmem"])), op=T.copy())
