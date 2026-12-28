# RUN: tilefoundry analyze %s:RegisterFullLikeRow %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 2
# RUN: tilefoundry schedule candidates %s:RegisterFullLikeRow %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 97
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 97
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:RegisterFullLikeRow %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:RegisterFullLikeRow --reload
# RUN: as_script %t.lowered.py > %t.reprinted.py
# RUN: diff %t.lowered.py %t.reprinted.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STORAGE

# STORAGE: T.{{(tensor_view|alloc_tensor)}}(

"""Materialize a register FullLike over one row of a register tile; it is typed as that row."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="row", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RegisterFullLikeRow:
    @func
    def row(x: Tensor[(2, 8), "f32"]) -> Tensor[(1, 8), "f32", "gmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _thread:
                held = tf.schedule((x, tf.empty(Tensor[(2, 8), "f32", (2, 8), "rmem"])), op=T.copy())
                top = held[0:1, :]
                low = tf.full_like(top, value=-1e999)
                selected = tf.where(top > 0.0, top, low)
                return tf.schedule((selected, tf.empty(Tensor[(1, 8), "f32", (1, 8), "gmem"])), op=T.copy())

# LAUNCH: launch(row,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
