# RUN: tilefoundry analyze %s:LoopStart %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:LoopStart %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 256
# SCHEDULE-NOT: $.functions[0].function_records.memory.peaks[{{[0-9]+}}].memory_level = "smem"

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:LoopStart %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

"""Start an inner range with arithmetic on the outer induction variable."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = 8
R = 32


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", R)))
class LoopStart:
    @func
    def gemm(x: Tensor[(2 * N * R,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("one",)) as _cta:
            with Mesh(("thread",), layout=(R,), names=("lane",)) as th:
                acc = tf.zeros(Tensor[(R,), "f32", ((R @ th.lane,), (1,)), "rmem"])
                for t in range(N):
                    for n in range((t * 3) // 2, 2 * N):
                        u = tf.schedule((x[n * R : n * R + R], tf.empty(Tensor[(R,), "f32", ((R @ th.lane,), (1,)), "rmem"])), op=T.copy())
                        acc = acc + u
                return tf.schedule((acc, tf.empty(Tensor[(R,), "f32", (R,)])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH-NOT: dynamic_smem={{-?[1-9][0-9]*}}
