# RUN: tilefoundry analyze %s:LoopVariableRebound %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:LoopVariableRebound %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 64
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 64
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:LoopVariableRebound %t.lowered.py
# RUN: roundtrip %t.lowered.py

"""Keep a tensor alive across a loop which reuses its authored name."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class LoopVariableRebound:
    @func
    def gemm(x: Tensor[(2, 4), "f32"]) -> Tensor[(2, 4), "f32", "rmem"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("t",)) as _threads:
                u = tf.zeros(Tensor[(2, 4), "f32", (2, 4), "rmem"])
                acc = tf.schedule((x, tf.empty(Tensor[(2, 4), "f32", (2, 4), "rmem"])), op=T.copy())
                for u in range(2):
                    part = tf.schedule((x, tf.empty(Tensor[(2, 4), "f32", (2, 4), "rmem"])), op=T.copy())
                    acc = tf.schedule((acc[:, :], part, acc), op=T.binary(kind=BinaryKind.ADD))
                return tf.insert_slice(u, acc, (0, 0))
