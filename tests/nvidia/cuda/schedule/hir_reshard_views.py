# RUN: tilefoundry analyze %s:ReshardViews %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:ReshardViews %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 32
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 32
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:ReshardViews %t.lowered.py
# RUN: roundtrip %t.lowered.py

"""Changing only global ownership and retaining a sharded layout are views."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 2), Topology("thread", 1)))
class ReshardViews:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(8,), "f32", "rmem"]:
        with Mesh(("cta",), layout=(2,), names=("b",)) as cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _threads:
                partitioned = tf.reshard(x, ((2 @ cta.b, 4), (4, 1)), "gmem")
                same = tf.reshard(partitioned, ((2 @ cta.b, 4), (4, 1)), "gmem")
                whole = tf.reshard(same, (8,), "gmem")
                return tf.schedule((whole, tf.empty(Tensor[(8,), "f32", (8,), "rmem"])), op=T.copy())
