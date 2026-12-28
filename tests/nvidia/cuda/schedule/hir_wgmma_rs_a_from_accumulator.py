# RUN: analyze %s:WGMMA_RS_A_FROM_ACCUMULATOR --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:WGMMA_RS_A_FROM_ACCUMULATOR --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:WGMMA_RS_A_FROM_ACCUMULATOR --reload

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.durations_ns.p = 11
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.mma_bf16_flops_per_issue.p = 32768
# SCHEDULE: details.mma_bound_by.p = "smem"
# SCHEDULE: details.rmem_peaks keys = ["thread@0:256#0", "thread@128:128#0", "thread@128:128#1", "thread@128:128#2", "thread@128:128#3", "thread@128:128#4"]
# SCHEDULE: details.rmem_peaks["thread@0:256#0"] = 10240
# SCHEDULE: details.rmem_peaks["thread@128:128#0"] = 4096
# SCHEDULE: details.rmem_peaks["thread@128:128#1"] = 4096
# SCHEDULE: details.rmem_peaks["thread@128:128#2"] = 10240
# SCHEDULE: details.rmem_peaks["thread@128:128#3"] = 10240
# SCHEDULE: details.rmem_peaks["thread@128:128#4"] = 8192
# SCHEDULE: details.smem_peak = 5120

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=5184{{[,)]}}

"""Read RS-form WGMMA A from a preceding WGMMA accumulator.

The first 64x16 product and the second atom's A share one CLayout_64x16
register arrangement. ``tf.cast`` narrows the first result to bf16 without
changing its layout or storage, so ``p = a @ b0`` feeds ``p @ b1`` without
leaving the issuing warpgroup's registers.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 64
K = 32
N0 = 16
N1 = 32
BK = 16
STAGES = 2


_HELD = (Split(2), Split(0), Split(4))


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256)),
)
class WGMMA_RS_A_FROM_ACCUMULATOR:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N0), "bf16"],
        b1: Tensor[(N0, N1), "bf16"],
    ) -> Tensor[(M, N1), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(2, 128),
                names=("role", "participant"),
            ) as threads:
                shared = T.cuda.sm90.Wgmma(
                    n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)
                register = T.cuda.sm90.Wgmma(n=32, dtype="bf16", form=T.cuda.sm90.Form.RS)

                with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                    p = tf.zeros(Tensor[(M, N0), "f32", ((4 @ _compute.warp, 2, 8 @ _compute.lane8, 2, 4 @ _compute.lane4, 2,), (16, 8, 1, 512, 128, 64)), "rmem"])

                for k in tf.tile(K, BK):
                    with threads[0, :32] as _loader:
                        lhs_ring = tf.empty(
                            Tensor[
                                (64, 16), "bf16",
                                Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))),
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

                    with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                        p = tf.schedule(
                            (p, lhs, rhs),
                            op=T.tiled_mma(atom=shared),
                        )

                with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                    value = tf.cast(p, dtype="bf16")
                    acc = tf.zeros(Tensor[(M, N1), "f32", ((4 @ _compute.warp, 2, 8 @ _compute.lane8, 4, 4 @ _compute.lane4, 2,), (16, 8, 1, 512, 128, 64)), "rmem"])

                for j in tf.tile(N0, BK):
                    with threads[0, :32] as _loader:
                        rhs_ring = tf.empty(
                            Tensor[
                                (16, 32), "bf16",
                                Layout(((2, 8), (4, 8)), ((64, 8), (128, 1))),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        rhs = tf.schedule(
                            (b1[j, :], rhs_ring),
                            op=T.copy_async_tensor(),
                        )

                    with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                        acc = tf.schedule(
                            (acc, value, rhs),
                            op=T.tiled_mma(atom=register),
                        )

                output = tf.zeros(Tensor[(M, N1), "bf16"])
                with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result
