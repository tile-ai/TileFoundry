# RUN: analyze %s:GEMM_RELU_GEMM_TILED --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: roundtrip %s:GEMM_RELU_GEMM_TILED

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.sites.accepted_matmuls = 0
# SCHEDULE: details.sites.matmul_refusals length = 2
# SCHEDULE: details.sites.matmul_refusals[0] length = 3
# SCHEDULE: details.sites.matmul_refusals[0][0] = "T.cuda.sm80.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][1] = "T.cuda.sm89.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][2] = "T.cuda.sm90.Wgmma"
# SCHEDULE: details.sites.matmul_refusals[1] length = 3
# SCHEDULE: details.sites.matmul_refusals[1][0] = "T.cuda.sm80.Mma"
# SCHEDULE: details.sites.matmul_refusals[1][1] = "T.cuda.sm89.Mma"
# SCHEDULE: details.sites.matmul_refusals[1][2] = "T.cuda.sm90.Wgmma"
# SCHEDULE: details.sites.matmuls = 2
# SCHEDULE: details.sites.reshards = 2
# SCHEDULE: details.sites.target = "nvidia.h200_sxm"

"""Tiled matmul-ReLU-matmul HIR input for the scheduling walkthrough.

ReLU is the first matmul's epilogue, so every op stays at tile level.
"""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 1024
N = 2048
K = 2048
BM = 32
BN = 16
BK = 32


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 512)))
class GEMM_RELU_GEMM_TILED:
    @func
    def gemm(a: Tensor[(M, K), "bf16"],
             b: Tensor[(K, N), "bf16"],
             c: Tensor[(N, N), "bf16"]) -> Tensor[(M, N), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("g",)) as _cta:
            first = tf.zeros(Tensor[(M, N), "bf16"])
            for m in tf.tile(M, BM):
                for n in tf.tile(N, BN):
                    acc = tf.zeros(Tensor[(BM, BN), "f32", (BM, BN), "rmem"])
                    for k in tf.tile(K, BK):
                        lhs = tf.cast(a[m, k], dtype="f32")
                        rhs = tf.cast(b[k, n], dtype="f32")
                        partial = tf.reshard(
                            tf.matmul(lhs, rhs), (BM, BN), "rmem"
                        )
                        acc = acc + partial
                    first = tf.insert_slice(first, tf.relu(tf.cast(acc, dtype="bf16")), (m, n))

            result = tf.zeros(Tensor[(M, N), "bf16"])
            for m2 in tf.tile(M, BM):
                for n2 in tf.tile(N, BN):
                    acc2 = tf.zeros(Tensor[(BM, BN), "f32", (BM, BN), "rmem"])
                    for k2 in tf.tile(N, BK):
                        lhs2 = tf.cast(first[m2, k2], dtype="f32")
                        rhs2 = tf.cast(c[k2, n2], dtype="f32")
                        partial2 = tf.reshard(
                            tf.matmul(lhs2, rhs2), (BM, BN), "rmem"
                        )
                        acc2 = acc2 + partial2
                    result = tf.insert_slice(result, tf.cast(acc2, dtype="bf16"), (m2, n2))
            return result
