# RUN: tilefoundry analyze %s:MnMajorB %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:MnMajorB %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 32768
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:MnMajorB %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SLOTS

# SLOTS: [[LHS:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# SLOTS-NEXT: 8192,
# SLOTS-NEXT: dtype="f16",
# SLOTS-NEXT: storage="smem",
# SLOTS-NEXT: layout=Layout(((8, 8), 16), ((512, 64), 1)) | Swizzle(3, 3, 3),
# SLOTS-NEXT: shape=(64, 16),
# SLOTS: T.copy(a, [[LHS]])
# SLOTS: [[RHS:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# SLOTS-NEXT: 0,
# SLOTS-NEXT: dtype="f16",
# SLOTS-NEXT: storage="smem",
# SLOTS-NEXT: layout=Layout((32, (2, 64)), (64, (2048, 1))) | Swizzle(3, 3, 3),
# SLOTS-NEXT: shape=(32, 128),

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:MnMajorB --reload

"""Admit an MN-major B descriptor with a wide leading byte offset."""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

A_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), 16), ((512, 64), 1)))
V_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout((32, (2, 64)), (64, (2048, 1))))
V_TOP = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((2, 8), (2, 64)), ((512, 64), (2048, 1))))

@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 128)))
class MnMajorB:
    @func
    def gemm(a: Tensor[(64, 16), "f16"], v: Tensor[(32, 128), "f16"]) -> Tensor[(64, 128), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as threads:
                output = tf.zeros(Tensor[(64, 128), "f32"])
                with threads[0, 0, 0] as _writer:
                    lhs = tf.schedule((a, tf.empty(Tensor[(64, 16), "f16", A_SMEM, "smem"])), op=T.copy())
                    rows = tf.schedule((v, tf.empty(Tensor[(32, 128), "f16", V_SMEM, "smem"])), op=T.copy())
                acc = tf.zeros(Tensor[(64, 128), "f32",
                    ((4 @ threads.warp, 2, 8 @ threads.lane8, 16, 4 @ threads.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem"])
                result = tf.schedule(
                    (acc, lhs, tf.bitcast(rows[0:16, :], V_TOP)),
                    op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=128, dtype="f16", form=T.cuda.sm90.Form.SS,
                                                         a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN)))
                return tf.insert_slice(output, result, (0, 0))

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=16384{{[,)]}}
