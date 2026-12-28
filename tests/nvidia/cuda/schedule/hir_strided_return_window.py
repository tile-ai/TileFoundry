# RUN: tilefoundry analyze %s:StridedReturnWindow %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:StridedReturnWindow %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 12288
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 12288
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:StridedReturnWindow %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: as_script %t.lowered.py > %t.reprinted.py
# RUN: diff %t.lowered.py %t.reprinted.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STORAGE

# STORAGE: T.{{(tensor_view|alloc_tensor)}}(

"""Keep a cropped 24x512 row's 512 stride when returning 24x256 elements."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 32), Topology("thread", 1)))
class StridedReturnWindow:
    @func
    def gemm(x: Tensor[(32, 14336), "bf16"]) -> Tensor[(24, 256), "bf16", "rmem"]:
        with Mesh(("cta",), layout=(32,), names=("t",)) as cta:
            row = x[cta.t:cta.t + 1, 0:12288]
            matrix = tf.reshape(row, new_shape=(24, 512))
            window = matrix[:, :256]
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                return tf.schedule((window, tf.empty(Tensor[(24, 256), "bf16", (24, 256) @ {cta.t @ V()}, "rmem"])), op=T.copy())
