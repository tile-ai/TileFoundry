# RUN: tilefoundry analyze %s:GEMM_8192X17408X5120_REGISTER_STORE %t.analysis1.json --compute-cost --memory --roofline --performance --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:GEMM_8192X17408X5120_REGISTER_STORE %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-DAG: $.functions[0].calls[10].performance.timeline.start_ns = 219
# SCHEDULE-DAG: $.functions[0].calls[10].performance.timeline.end_ns = 779
# SCHEDULE-DAG: $.functions[0].calls[10]["compute-cost"].flops.bf16.logical = 4194304
# SCHEDULE-DAG: $.functions[0].calls[10].roofline.bound_by = "compute"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 196608

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:GEMM_8192X17408X5120_REGISTER_STORE %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=196704{{[,)]}}

"""Store the winning four-stage schedule directly from registers.

A and B each occupy one SW128 TMA box. A 64x256x16 WGMMA repeats twice over M
and four times over K, then ``tf.insert_slice`` copies each thread's narrowed
register fragment into the output window. The sibling TMA-store fixture stages
the same finished tile through shared memory instead.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 8192
K = 5120
N = 17408
BM = 128
BN = 256
BK = 64
STAGES = 4


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class GEMM_8192X17408X5120_REGISTER_STORE:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                out = tf.zeros(Tensor[(M, N), "bf16"])
                for m in tf.tile(M, BM):
                    for n in tf.tile(N, BN):
                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            acc = tf.zeros(Tensor[(BM, BN), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 32, 4 @ _compute.lane4, 2,), (16384, 16, 8, 1, 512, 128, 64)), "rmem"])

                        for k in tf.tile(K, BK):
                            with threads[0, :32] as _loader:
                                lhs_ring = tf.empty(
                                    Tensor[
                                        (128, 64), "bf16",
                                        Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                lhs = tf.schedule(
                                    (a[m, k], lhs_ring),
                                    op=T.copy_async_tensor(),
                                )
                                rhs_ring = tf.empty(
                                    Tensor[
                                        (64, 256), "bf16",
                                        Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                rhs = tf.schedule(
                                    (b[k, n], rhs_ring),
                                    op=T.copy_async_tensor(),
                                )

                            with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                                acc = tf.schedule(
                                    (acc, lhs, rhs),
                                    op=T.tiled_mma(atom=wgmma),
                                    repeat=(2, 1, 4),
                                )

                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            tile_out = tf.cast(acc, dtype="bf16")
                            out = tf.insert_slice(out, tile_out, (m, n))
                return out
