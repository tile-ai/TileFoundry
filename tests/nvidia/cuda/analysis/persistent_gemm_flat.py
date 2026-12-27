# RUN: analyze %s:PersistentGemmFlat.gemm --units 0:1 | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: details["PersistentGemmFlat.gemm"].loops.ki.trips = 128
# CASE0: details["PersistentGemmFlat.gemm"].loops.t.trips = 30
# CASE0: details["PersistentGemmFlat.gemm"].writes.t.out[0].disjoint = true
# CASE0: details["PersistentGemmFlat.gemm"].writes.t.out[0].precision = "exact"
# CASE0: functions[0].calls[14].memory.footprint.buffers.out_2.gmem.logical = 2162688
# CASE0: functions[0].calls[14].memory.footprint.buffers.out_2.gmem.per_unit = []
# CASE0: functions[0].calls[14].memory.footprint.buffers.out_2.gmem.total = 2162688
# CASE0: functions[0].calls[14].memory.footprint.buffers.v20.gmem.logical = 16384
# CASE0: functions[0].calls[14].memory.footprint.buffers.v20.gmem.per_unit = []
# CASE0: functions[0].calls[14].memory.footprint.buffers.v20.gmem.total = 16384
# CASE0: functions[0].calls[14].memory.footprint.precision = "exact"
# CASE0: functions[0].calls[14].value = "out_2:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.footprint.buffers{{.*}}
# CASE0: functions[0].function_records.memory.footprint.buffers.a.gmem.logical = 8192
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.a.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.a.gmem.total = 31457280
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.b.gmem.logical = 270336
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.b.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.b.gmem.total = 1038090240
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.out_2.gmem.logical = 2162688
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.out_2.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.out_2.gmem.total = 64880640
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.v20.gmem.logical = 32768
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.v20.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.footprint.buffers.v20.gmem.total = 983040
# CASE0-NOT: functions[0].function_records.memory.footprint.buffers{{.*}}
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

"""Persistent GEMM with a one-dimensional grid-stride CTA schedule."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 3840
N = 4224
K = 4096
BM = 64
BN = 64
BK = 32
GRID_M = M // BM
GRID_N = N // BN
NUM_TILES = GRID_M * GRID_N
NBLOCKS = 132


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", NBLOCKS),),
)
class PersistentGemmFlat:
    """Each of 132 CTAs walks the flattened output-tile space by grid stride."""

    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "f32"]:
        with Mesh(("cta",), layout=(NBLOCKS,), names=("i",)) as cta:
            out = tf.zeros(Tensor[(M, N), "f32"])
            for t in range(cta.i, NUM_TILES, NBLOCKS):
                mi = (t // GRID_N) * BM
                ni = (t % GRID_N) * BN
                acc = tf.zeros(Tensor[(BM, BN), "f32", (BM, BN), "rmem"])
                for ki in tf.tile(K, BK):
                    lhs = tf.reshard(a[mi : mi + BM, ki], (BM, BK), "smem")
                    rhs = tf.reshard(b[ki, ni : ni + BN], (BK, BN), "smem")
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
    "GRID_M",
    "GRID_N",
    "K",
    "M",
    "N",
    "NBLOCKS",
    "NUM_TILES",
    "PersistentGemmFlat",
]
