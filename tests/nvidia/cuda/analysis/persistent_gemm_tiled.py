# RUN: analyze %s:PersistentGemmTiled.gemm --units 0,0:1,0 | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: details["PersistentGemmTiled.gemm"].loops.ki.trips = 128
# CASE0: details["PersistentGemmTiled.gemm"].loops.mi.trips = 5
# CASE0: details["PersistentGemmTiled.gemm"].loops.ni.trips = 6
# CASE0: details["PersistentGemmTiled.gemm"].writes.ni.out[0].disjoint = true
# CASE0: details["PersistentGemmTiled.gemm"].writes.ni.out[0].precision = "exact"
# CASE0: functions[0].calls[6]["compute-cost"].flops.bf16.per_unit[0] = 262144
# CASE0: functions[0].calls[6].memory.operands[0].arg = 0
# CASE0: functions[0].calls[6].memory.operands[0].name = "lhs"
# CASE0: functions[0].calls[6].memory.operands[0].read = 4096
# CASE0: functions[0].calls[6].memory.operands[0].type = "bf16[64,32] smem"
# CASE0: functions[0].calls[6].memory.operands[0].write = 0
# CASE0: functions[0].calls[6].memory.operands[1].arg = 1
# CASE0: functions[0].calls[6].memory.operands[1].name = "rhs"
# CASE0: functions[0].calls[6].memory.operands[1].read = 4096
# CASE0: functions[0].calls[6].memory.operands[1].type = "bf16[32,64] smem"
# CASE0: functions[0].calls[6].memory.operands[1].write = 0
# CASE0: functions[0].calls[6].memory.operands[2].arg = "result"
# CASE0: functions[0].calls[6].memory.operands[2].name = "product"
# CASE0: functions[0].calls[6].memory.operands[2].read = 0
# CASE0: functions[0].calls[6].memory.operands[2].type = "f32[64,64] rmem"
# CASE0: functions[0].calls[6].memory.operands[2].write = 16384
# CASE0: functions[0].calls[6].value = "product:{{[0-9]+}}"
# CASE0: functions[0].function_records.memory.footprint.buffers.a.gmem.logical = 49152
# CASE0: functions[0].function_records.memory.footprint.buffers.b.gmem.logical = 45056
# CASE0: functions[0].function_records.memory.footprint.precision = "exact"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 130940928
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 32768
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 8192
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Persistent GEMM with a two-dimensional rectangular CTA schedule."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 3840
N = 4224
K = 4096
BM = 64
BN = 64
BK = 32
BX = 12
BY = 11


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", BX * BY),),
)
class PersistentGemmTiled:
    """Each of 132 CTAs owns one rectangle of output tiles."""

    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "f32"]:
        with Mesh(("cta",), layout=(BX, BY), names=("x", "y")) as cta:
            out = tf.zeros(Tensor[(M, N), "f32"])
            for mi in tf.tile(cta.x * (M // BX), (cta.x + 1) * (M // BX), BM):
                for ni in tf.tile(cta.y * (N // BY), (cta.y + 1) * (N // BY), BN):
                    acc = tf.zeros(Tensor[(BM, BN), "f32", (BM, BN), "rmem"])
                    for ki in tf.tile(K, BK):
                        lhs = tf.reshard(a[mi, ki], (BM, BK), "smem")
                        rhs = tf.reshard(b[ki, ni], (BK, BN), "smem")
                        product = tf.matmul(lhs, rhs, out_dtype="f32")
                        acc = acc + tf.reshard(product, (BM, BN), "rmem")
                    out = tf.insert_slice(
                        out,
                        tf.reshard(acc, (BM, BN), "gmem"),
                        (mi, ni),
                    )
            return out


__all__ = [
    "BK",
    "BM",
    "BN",
    "BX",
    "BY",
    "K",
    "M",
    "N",
    "PersistentGemmTiled",
]
