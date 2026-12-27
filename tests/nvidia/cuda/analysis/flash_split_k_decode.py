# RUN: roundtrip %s:FlashSplitKDecode | filecheck %s --check-prefix=TOPOLOGY

# TOPOLOGY: topologies=(Topology("cta", 128),)

# RUN: analyze %s:FlashSplitKDecode.flash_split_k_decode --dim ctx=128 | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 526464
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 512
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 34084
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Split-K decode attention over a two-dimensional CTA mesh.

The head axis owns one attention head per CTA group and the worker axis splits
the context. Each worker starts at its own ``here * BLOCK`` offset and advances
by ``BLOCK * WORKERS``, so its K/V windows are disjoint and the workers cover
the complete context together. The loop keeps an online ``(m, l, acc)`` state
per worker. A second reshard broadcasts those slots across the worker axis;
the final max and weighted sums are explicit log-sum-exp combination rather
than a ``Partial`` value.
"""

from __future__ import annotations

import math

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

HEADS = 16
WORKERS = 8
HEAD_DIM = 64
BLOCK = 128
CTX = DimVar("ctx", 1, 65_536)
SCALE = 1.0 / math.sqrt(HEAD_DIM)


@module(
    entry="flash_split_k_decode",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", HEADS * WORKERS),),
)
class FlashSplitKDecode:
    @func
    def flash_split_k_decode(
        q: Tensor[(1, 1, HEADS, HEAD_DIM), "bf16"],
        k_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ) -> Tensor[(1, 1, HEADS, HEAD_DIM), "bf16"]:
        with Mesh(("cta",), layout=(HEADS, WORKERS), names=("head", "w")) as cta:
            qh = tf.reshard(q, (1, 1, HEADS @ cta.head, HEAD_DIM), "smem")
            queries = tf.transpose(tf.cast(qh, dtype="f32"), perm=(0, 2, 1, 3))
            scaled = queries * tf.full_like(queries, value=SCALE)

            m_slots = tf.zeros(Tensor[(WORKERS @ cta.w, HEADS @ cta.head, 1, 1), "f32", "smem"])
            acc_slots = tf.zeros(
                Tensor[
                    (WORKERS @ cta.w, HEADS @ cta.head, 1, HEAD_DIM),
                    "f32",
                    "smem",
                ]
            )
            m = tf.full_like(m_slots, value=-1e30)
            l = tf.full_like(m_slots, value=0.0)
            acc = tf.full_like(acc_slots, value=0.0)

            for c in tf.tile(CTX, BLOCK * WORKERS):
                base = c + cta.w * BLOCK
                kb = tf.reshard(
                    k_cache[:, base : base + BLOCK, :, :],
                    (1, BLOCK, HEADS @ cta.head, HEAD_DIM),
                    "smem",
                )
                vb = tf.reshard(
                    v_cache[:, base : base + BLOCK, :, :],
                    (1, BLOCK, HEADS @ cta.head, HEAD_DIM),
                    "smem",
                )
                keys = tf.transpose(kb, perm=(0, 2, 3, 1))
                values = tf.transpose(vb, perm=(0, 2, 1, 3))
                scores = tf.reshard(
                    tf.matmul(tf.cast(scaled, dtype="bf16"), keys, out_dtype="f32"),
                    (1, HEADS @ cta.head, 1, BLOCK),
                    "smem",
                )
                block_m = tf.reduce(scores, axes=(-1,), keepdim=True, kind="max")
                next_m = tf.max(m, block_m)
                correction = tf.exp(m - next_m)
                weights = tf.exp(scores - next_m)
                l = l * correction + tf.reduce(weights, axes=(-1,), keepdim=True, kind="sum")
                acc = acc * correction + tf.reshard(
                    tf.matmul(tf.cast(weights, dtype="bf16"), values, out_dtype="f32"),
                    (WORKERS @ cta.w, HEADS @ cta.head, 1, HEAD_DIM),
                    "smem",
                )
                m = next_m

            all_m = tf.reshard(m, (WORKERS, HEADS @ cta.head, 1, 1), "smem")
            all_l = tf.reshard(l, (WORKERS, HEADS @ cta.head, 1, 1), "smem")
            all_acc = tf.reshard(acc, (WORKERS, HEADS @ cta.head, 1, HEAD_DIM), "smem")
            global_m = tf.reduce(all_m, axes=(0,), keepdim=False, kind="max")
            weights = tf.exp(all_m - global_m)
            global_l = tf.reduce(weights * all_l, axes=(0,), keepdim=False, kind="sum")
            global_acc = tf.reduce(weights * all_acc, axes=(0,), keepdim=False, kind="sum")
            output = tf.cast(global_acc / global_l, dtype="bf16")
            output = tf.reshape(output, new_shape=(1, 1, HEADS, HEAD_DIM))
            return tf.reshard(output, (1, 1, HEADS @ cta.head, HEAD_DIM), "gmem")


flash_split_k_decode = FlashSplitKDecode.entry_function()

__all__ = [
    "FlashSplitKDecode",
    "flash_split_k_decode",
    "BLOCK",
    "CTX",
    "HEADS",
    "WORKERS",
]
