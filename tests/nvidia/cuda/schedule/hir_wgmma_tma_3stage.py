# RUN: analyze %s:WGMMA_TMA_3STAGE --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:WGMMA_TMA_3STAGE --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.lifetimes.rmem length = 3
# SCHEDULE: details.lifetimes.rmem[0] = 4096
# SCHEDULE: details.lifetimes.rmem[1] = 8192
# SCHEDULE: details.lifetimes.rmem[2] = 8192
# SCHEDULE: details.lifetimes.smem length = 2
# SCHEDULE: details.lifetimes.smem[0] = 1536
# SCHEDULE: details.lifetimes.smem[1] = 12288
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

"""Stage TMA transfers three deep for two 64x16 WGMMA groups.

The shared descriptors tile each 64x16x16 operand over two M groups, and the
register arrangement is held by the corresponding pair of warpgroups.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 128
N = 16
K = 64
BK = 16
STAGES = 3


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class WGMMA_TMA_3STAGE:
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

                output = tf.zeros(Tensor[(M, N), "bf16"])
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result
