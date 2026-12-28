# RUN: analyze %s:WGMMA_SWIZZLED_SMEM --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:WGMMA_SWIZZLED_SMEM --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:WGMMA_SWIZZLED_SMEM --reload

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks keys = ["thread@0:256#0", "thread@128:128#0", "thread@128:128#1", "thread@128:128#2"]
# SCHEDULE: details.rmem_peaks["thread@0:256#0"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:128#0"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:128#1"] = 8192
# SCHEDULE: details.rmem_peaks["thread@128:128#2"] = 8192
# SCHEDULE: details.smem_peak = 7168

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=7232{{[,)]}}

"""Stage a two-stage 64x32 WGMMA through swizzled shared memory.

The transfer layout states each descriptor's contiguous run. B spans 32 bf16
values across N and therefore uses its widest 64-byte swizzle; A remains the
unswizzled K-major descriptor, whose 16-element K row is 32 bytes. The atom and
accumulator otherwise match the K-major baseline fixture. B uses a window 128
bytes into its allocation, outside the 512-byte swizzle period boundary.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 64
N = 32
K = 32
BK = 16
STAGES = 2


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256)),
)
class WGMMA_SWIZZLED_SMEM:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(2, 128),
                names=("role", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=32, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                    acc = tf.zeros(Tensor[(M, N), "f32", ((4 @ _compute.warp, 2, 8 @ _compute.lane8, 4, 4 @ _compute.lane4, 2,), (16, 8, 1, 512, 128, 64)), "rmem"])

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
                                (18, 32), "bf16",
                                Layout((18, 32), (32, 1)) | Swizzle(2, 3, 3),
                                "smem",
                            ],
                            buffers=STAGES,
                        )
                        rhs = tf.schedule(
                            (b[k, :], rhs_ring[2:18, :]),
                            op=T.copy_async_tensor(),
                        )

                    with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                        acc = tf.schedule(
                            (acc, lhs, rhs),
                            op=T.tiled_mma(atom=wgmma),
                        )

                output = tf.zeros(Tensor[(M, N), "bf16"])
                with Mesh(threads[1, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _compute:
                    result = tf.cast(acc, dtype="bf16")
                    result = tf.insert_slice(output, result, (0, 0))
                return result
