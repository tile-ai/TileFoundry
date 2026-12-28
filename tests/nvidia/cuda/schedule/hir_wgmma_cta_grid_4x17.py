# RUN: analyze %s:WGMMA_CTA_GRID_4X17 --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:WGMMA_CTA_GRID_4X17 --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["thread@0:384#0", "thread@128:256#0", "thread@128:256#1", "thread@128:256#2"]
# SCHEDULE: details.rmem_peaks["thread@0:384#0"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:256#0"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:256#1"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:256#2"] = 8192
# SCHEDULE: details.smem_peak = 13824

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=13920{{[,)]}}

"""Launch the three-stage WGMMA schedule over a 4 by 17 CTA grid.

The odd, strided grid distinguishes CTA axes from thread axes. Every CTA keeps
the single-CTA fixture's tile, atom, stage count, operand layouts, shared
memory, register fragments, and issuing warpgroups. Each CTA stores its tile at
its own place in the grid, so no two CTAs write one element.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 128
N = 16
K = 64
BK = 16
STAGES = 3
GRID_M = 4
GRID_N = 17


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", GRID_M * GRID_N), Topology("thread", 384)),
)
class WGMMA_CTA_GRID_4X17:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(GRID_M * M, GRID_N * N), "bf16", "umat"]:
        with Mesh(("cta",), layout=(GRID_M, GRID_N), names=("bm", "bn")) as blocks:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 2, 4 @ _compute.lane4, 2,), (1024, 16, 8, 1, 512, 128, 64)), "rmem"])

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
                                (16, 16), "bf16",
                                Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))),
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
                        )

                output = tf.empty(Tensor[(GRID_M * M, GRID_N * N), "bf16"])
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (blocks.bm * M, blocks.bn * N))
                return result
