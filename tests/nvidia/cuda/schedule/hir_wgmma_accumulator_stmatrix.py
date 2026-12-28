# RUN: tilefoundry analyze %s:StoreP %t.analysis1.json --memory --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:StoreP %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 12288
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 6144

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:StoreP %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: not emit %t.lowered.py 2>&1 | filecheck %s --check-prefix=CODEGEN
# CODEGEN: no codegen handler for StMatrix on cuda.Target

"""Store a narrowed WGMMA accumulator into SW32 shared memory."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

P_SMEM = ComposedLayout(Swizzle(1, 3, 3), 0, Layout(((4, 2, 8), (3, 16)), ((256, 128, 16), (1024, 1))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 128)))
class StoreP:
    @func
    def gemm(s: Tensor[(64, 48), "f32"]) -> Tensor[(64, 48), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("one",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as g:
                acc = tf.schedule(
                    (s, tf.empty(Tensor[(64, 48), "f32", ((4 @ g.warp, 2, 8 @ g.lane8, 6, 4 @ g.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem"])),
                    op=T.copy(),
                )
                p = tf.cast(acc, dtype="bf16")
                p_s = tf.schedule((p, tf.empty(Tensor[(64, 48), "bf16", P_SMEM, "smem"])), op=T.stmatrix())
                return tf.schedule((p_s, tf.empty(Tensor[(64, 48), "bf16", (64, 48)])), op=T.copy())

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=6144{{[,)]}}
