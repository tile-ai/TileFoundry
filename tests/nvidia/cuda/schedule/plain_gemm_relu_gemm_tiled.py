# RUN: roundtrip %s:GEMM_RELU_GEMM_TILED
# SCHEDULE_CANDIDATES-DAG: $.lines length = 13
# RUN: tilefoundry schedule candidates %s:GEMM_RELU_GEMM_TILED %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].candidates = []
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[1].id = "T.cuda.sm80.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[2].id = "T.cuda.sm89.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[2].refused[0].id = "T.cuda.sm90.Wgmma"
# SCHEDULE_CANDIDATES-DAG: $.lines[3].op = "tf.reshard"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].op = "tf.matmul"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].candidates = []
# SCHEDULE_CANDIDATES-DAG: $.lines[9].refused[1].id = "T.cuda.sm80.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].refused[2].id = "T.cuda.sm89.Mma"
# SCHEDULE_CANDIDATES-DAG: $.lines[9].refused[0].id = "T.cuda.sm90.Wgmma"
# SCHEDULE_CANDIDATES-DAG: $.lines[10].op = "tf.reshard"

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
