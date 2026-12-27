# RUN: analyze %s:Fixed.scan --cli-source %s:Fixed.scan | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:OutOfWindow.oob --cli-source %s:OutOfWindow.oob | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:Strided.scan --cli-source %s:Strided.scan | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 4352,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 0,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 1408,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 5120,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 0,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "functions": [
# CASE2: {
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 4352,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 0,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "smem",
# CASE2-NEXT: "peak_bytes": 1408,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

"""Mesh-coordinate slice starts used by installed diagnostic smoke tests."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

D, BLK, W, N = 64, 8, 4, 32
_H200, _CTA = cuda.Target("nvidia.h200_sxm"), Topology("cta", W)


@module(entry="scan", target=_H200, topologies=(_CTA,))
class Fixed:
    @func
    def scan(x: Tensor[(1, N, D), "bf16"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            acc = tf.full_like(tf.zeros(Tensor[(W @ m.w, 1, D), "f32", "smem"]), value=0.0)
            for t in tf.tile(N, BLK * W):
                b0 = t
                blk = tf.reshard(x[:, b0 : b0 + BLK, :], (1, BLK, D), "smem")
                acc = acc + tf.cast(
                    tf.reduce(blk, axes=(1,), keepdim=True, kind="sum"), dtype="f32"
                )
            ga = tf.reshard(acc, (W, 1, D), "smem")
            return tf.reshape(
                tf.reshard(
                    tf.reduce(ga, axes=(0,), keepdim=False, kind="sum"),
                    (1, D),
                    "gmem",
                ),
                new_shape=(1, D),
            )


@module(entry="scan", target=_H200, topologies=(_CTA,))
class Strided:
    @func
    def scan(x: Tensor[(1, N, D), "bf16"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            acc = tf.full_like(tf.zeros(Tensor[(W @ m.w, 1, D), "f32", "smem"]), value=0.0)
            for t in tf.tile(N, BLK * W):
                b0 = t + m.w * BLK
                blk = tf.reshard(x[:, b0 : b0 + BLK, :], (1, BLK, D), "smem")
                acc = acc + tf.cast(
                    tf.reduce(blk, axes=(1,), keepdim=True, kind="sum"), dtype="f32"
                )
            ga = tf.reshard(acc, (W, 1, D), "smem")
            return tf.reshape(
                tf.reshard(
                    tf.reduce(ga, axes=(0,), keepdim=False, kind="sum"),
                    (1, D),
                    "gmem",
                ),
                new_shape=(1, D),
            )


@module(entry="oob", target=_H200, topologies=(_CTA,))
class OutOfWindow:
    @func
    def oob(x: Tensor[(1, N, D), "bf16"]) -> Tensor[(1, BLK, D), "bf16"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as _mesh:
            bad = x[:, N : N + BLK, :]
            return tf.reshard(bad, (1, BLK, D), "gmem")
