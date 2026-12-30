# RUN: tilefoundry analyze %s:VaryingRingBitcast %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: not tilefoundry schedule candidates %s:VaryingRingBitcast %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].peak_bytes = 8192
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[0].peak_bytes = 8192
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 8192
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 36864

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:VaryingRingBitcast %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=36960{{[,)]}}

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 3
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 90112
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 8192
# CASE0: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[2].peak_bytes = 36864

"""Each CTA holds its own swizzled K ring in shared memory; the WGMMA reads it through a bitcast.

The ring and its bitcast both state Varying on ``row``, so each CTA's copy is
re-laid out alone under the plain address layouts. The ring's layout is
nested, as a TMA ring of a K-major tile is.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Q_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), (3, 4, 16)), ((512, 64), (4096, 16, 1))))
K_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout((32, (3, 64)), (64, (2048, 1))))
K_T16 = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((3, 4, 16), (4, 8)), ((2048, 16, 1), (512, 64))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 2), Topology("thread", 384)))
class VaryingRingBitcast:
    @func
    def gemm(q: Tensor[(128, 192), "bf16"], k: Tensor[(64, 192), "bf16"]) -> Tensor[(128, 32), "f32"]:
        with Mesh(("cta",), layout=(2,), names=("row",)) as cta:
            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                out = tf.empty(Tensor[(128, 32), "f32"])
                with threads[0, :32] as _loader:
                    q_s = tf.schedule((q[cta.row * 64:cta.row * 64 + 64, :], tf.empty(Tensor[(64, 192), "bf16", Q_SMEM @ {cta.row @ V()}, "smem"])), op=T.copy_async_tensor())
                    k_s = tf.schedule((k[cta.row * 32:cta.row * 32 + 32, :], tf.empty(Tensor[(32, 192), "bf16", K_SMEM @ {cta.row @ V()}, "smem"])), op=T.copy_async_tensor())
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as cg:
                    s = tf.schedule(
                        (tf.zeros(Tensor[(64, 32), "f32", ((4 @ cg.warp, 2, 8 @ cg.lane8, 2 @ cg.group, 2, 4 @ cg.lane4, 2), (16, 8, 1, 1024, 512, 128, 64)) @ {cta.row @ V()}, "rmem"]),
                         q_s, tf.bitcast(k_s, K_T16 @ {cta.row @ V()})),
                        op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K)),
                    )
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _epilogue:
                    staged = tf.schedule((s, tf.empty(Tensor[(64, 32), "f32", (64, 32) @ {cta.row @ V()}, "smem"])), op=T.copy())
                with threads[0, :32] as _storer:
                    stored = tf.schedule((staged, tf.empty(Tensor[(64, 32), "f32", (64, 32)])), op=T.copy())
                    return tf.insert_slice(out, stored, (cta.row * 64, 0))
