# RUN: roundtrip %s:Fixed.scan
# RUN: tilefoundry analyze %s:Fixed.scan %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:OutOfWindow.oob %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:Strided.scan %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 3
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 4352
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[2].peak_bytes = 1408

# CASE1: $.functions[0].function_records.memory.peaks length = 2
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 5120
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

# CASE2: $.functions[0].function_records.memory.peaks length = 3
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 4352
# CASE2: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE2: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE2: $.functions[0].function_records.memory.peaks[2].peak_bytes = 1408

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
