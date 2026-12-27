# RUN: analyze %s:PersistentGemmTiled.gemm --units 0,0:1,0 | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "details": {
# CASE0: "PersistentGemmTiled.gemm": {
# CASE0: "loops": {
# CASE0: "ki": {
# CASE0-NEXT: "trips": 128,
# CASE0: "mi": {
# CASE0-NEXT: "trips": 5,
# CASE0: "ni": {
# CASE0-NEXT: "trips": 6,
# CASE0: "writes": {
# CASE0: "ni": {
# CASE0: "out": [
# CASE0: "disjoint": true,
# CASE0-NEXT: "precision": "exact"
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "compute-cost": {
# CASE0: "flops": {
# CASE0: "bf16": {
# CASE0: "per_unit": [
# CASE0: 262144{{$}}
# CASE0: ],
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: "memory": {
# CASE0: "operands": [
# CASE0: {
# CASE0: "arg": 0,
# CASE0: "name": "lhs",
# CASE0: "read": 4096,
# CASE0: "type": "bf16[64,32] smem",
# CASE0: "write": 0{{$}}
# CASE0: },
# CASE0: {
# CASE0: "arg": 1,
# CASE0: "name": "rhs",
# CASE0: "read": 4096,
# CASE0: "type": "bf16[32,64] smem",
# CASE0: "write": 0{{$}}
# CASE0: },
# CASE0: {
# CASE0: "arg": "result",
# CASE0: "name": "product",
# CASE0: "read": 0,
# CASE0: "type": "f32[64,64] rmem",
# CASE0: "write": 16384{{$}}
# CASE0: }
# CASE0: ],
# CASE0: },
# CASE0: "value": "product:{{[0-9]+}}"
# CASE0: },
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "footprint": {
# CASE0: "buffers": {
# CASE0: "a": {
# CASE0: "gmem": {
# CASE0: "logical": 49152,
# CASE0: }
# CASE0: },
# CASE0: "b": {
# CASE0: "gmem": {
# CASE0: "logical": 45056,
# CASE0: }
# CASE0: },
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
