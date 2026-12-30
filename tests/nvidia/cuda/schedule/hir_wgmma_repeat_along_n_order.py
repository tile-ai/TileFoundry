# RUN: tilefoundry analyze %s:WGMMA_REPEAT_ALONG_N_ORDER %t.analysis1.json --compute-cost --memory --roofline --performance --json
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:WGMMA_REPEAT_ALONG_N_ORDER %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE-DAG: $.functions[0].calls[9].performance.timeline.start_ns = 354
# SCHEDULE-DAG: $.functions[0].calls[9].performance.timeline.end_ns = 494
# SCHEDULE-DAG: $.functions[0].calls[9]["compute-cost"].flops.bf16.logical = 1048576
# SCHEDULE-DAG: $.functions[0].calls[9].roofline.bound_by = "compute"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[0].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].peak_bytes = 131072
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 24576

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:WGMMA_REPEAT_ALONG_N_ORDER %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=ISSUES
# ISSUES-COUNT-4: T.tiled_mma(
# ISSUES-NOT: T.tiled_mma(
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STATIC --allow-empty
# STATIC-NOT: for o_
# STATIC: {{\w+}}[0:0 + 64, 0:0 + 64]
# STATIC-NOT: for o_
# STATIC: {{\w+}}[0:0 + 64, 64:64 + 64]
# STATIC-NOT: for o_
# STATIC: {{\w+}}[0:0 + 64, 128:128 + 64]
# STATIC-NOT: for o_
# STATIC: {{\w+}}[0:0 + 64, 192:192 + 64]
# STATIC-NOT: for o_
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=24672{{[,)]}}

"""A 256-wide schedule whose authored order makes N the outer atom loop.

The N repeat is a true loop. Its authored order makes each warpgroup walk N
outside M, with K innermost.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 128
N = 256
K = 32
BK = 16
STAGES = 2


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class WGMMA_REPEAT_ALONG_N_ORDER:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=64, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 4, 8, 4 @ _compute.lane4, 2,), (16384, 16, 8, 1, 4096, 512, 128, 64)), "rmem"])

                for k in tf.tile(K, BK):
                    with threads[0, :32] as _loader:
                        lhs_ring = tf.empty(
                            Tensor[
                                (128, 16), "bf16",
                                Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1))),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        lhs = tf.schedule(
                            (a[:, k], lhs_ring),
                            op=T.copy_async_tensor(),
                        )
                        rhs_ring = tf.empty(
                            Tensor[
                                (16, 256), "bf16",
                                Layout(((2, 8), (4, 8, 8)), ((64, 8), (1024, 128, 1))),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        rhs = tf.schedule(
                            (b[k, :], rhs_ring),
                            op=T.copy_async_tensor(),
                        )

                    with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                        acc = tf.schedule(
                            (acc, lhs, rhs),
                            op=T.tiled_mma(atom=wgmma),
                            repeat=(2, 4, 1),
                            order=(1, 0, 2),
                        )

                output = tf.zeros(Tensor[(M, N), "bf16"])
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result
