# RUN: analyze %s:PersistentGemmFlat.gemm --units 0:1 | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "details": {
# CASE0: "PersistentGemmFlat.gemm": {
# CASE0: "loops": {
# CASE0: "ki": {
# CASE0-NEXT: "trips": 128,
# CASE0: "t": {
# CASE0-NEXT: "trips": 30,
# CASE0: "writes": {
# CASE0: "t": {
# CASE0: "out": [
# CASE0: "disjoint": true,
# CASE0-NEXT: "precision": "exact"
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "memory": {
# CASE0: "footprint": {
# CASE0: "buffers": {
# CASE0: "out_2": {
# CASE0: "gmem": {
# CASE0: "logical": 2162688,
# CASE0: "per_unit": [],
# CASE0: "total": 2162688{{$}}
# CASE0: }
# CASE0: },
# CASE0: "v20": {
# CASE0: "gmem": {
# CASE0: "logical": 16384,
# CASE0: "per_unit": [],
# CASE0: "total": 16384{{$}}
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "precision": "exact"
# CASE0: },
# CASE0: },
# CASE0: "value": "out_2:{{[0-9]+}}"
# CASE0: }
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "footprint": {
# CASE0: "buffers": {
# CASE0: "a": {
# CASE0: "gmem": {
# CASE0: "logical": 8192,
# CASE0: }
# CASE0: },
# CASE0: "b": {
# CASE0: "gmem": {
# CASE0: "logical": 270336,
# CASE0: }
# CASE0: },
# CASE0: "out_2": {
# CASE0: "gmem": {
# CASE0: "logical": 2162688,
# CASE0: }
# CASE0: },
# CASE0: "v20": {
# CASE0: "gmem": {
# CASE0: "logical": 32768,
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "precision": "exact"
# CASE0: },
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 130940928,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 32768,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 8192,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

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
