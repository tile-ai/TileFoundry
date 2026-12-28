# RUN: evaluate %s:FractionalAttention.prefill %s:Reference.prefill --dim seq=128 --dim ctx=1 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:FractionalAttention.prefill %s:Reference.prefill --dim seq=130 --dim ctx=1 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:FractionalAttention.decode %s:Reference.decode --dim seq=1 --dim ctx=128 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:FractionalAttention.decode %s:Reference.decode --dim seq=1 --dim ctx=130 --rtol 0.02 --atol 0.02
# RUN: as_script %s:PrefillDecodeAttention | filecheck %s --check-prefix=ATTENTION

# ATTENTION-LABEL: @attend.specialize(
# ATTENTION-DAG: tf.arange(
# ATTENTION-DAG: tf.where(
# ATTENTION-LABEL: @attend.specialize(
# ATTENTION-NOT: @attend.specialize(
# ATTENTION-DAG: tf.arange(
# ATTENTION-DAG: tf.where(
# ATTENTION-NOT: @attend.specialize(

# RUN: tilefoundry analyze %s:PrefillDecodeAttention.attend %t.analysis1.json --compute-cost --memory --roofline --performance --json --dim seq=128 --dim ctx=128
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 3
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1310720
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 65536
# CASE0: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[2].peak_bytes = 231424

"""Placed causal attention with one open dimension in each execution regime.

Decode places a one-token query while scanning an open context. Prefill places
an open query sequence, then scans every key block for each query block while
masking positions beyond the global causal boundary.
"""

from __future__ import annotations

import math

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

SEQ = DimVar("seq", 1, 4096)
CTX = DimVar("ctx", 1, 4096)

HEADS = 16
HEAD_DIM = 64
BLOCK = 128
SCALE = 1.0 / math.sqrt(HEAD_DIM)


@module(
    entry="attend",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", HEADS),),
)
class PrefillDecodeAttention:
    @func
    def attend(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        k_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ) -> Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"]:
        pass

    @attend.specialize(pattern.Range("seq", 1, 1))
    def decode(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        k_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ) -> Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"]:
        with Mesh(("cta",), layout=(HEADS,), names=("head",)) as cta:
            padded_k = tf.insert_slice(
                tf.zeros(Tensor[(1, ceildiv(CTX, BLOCK) * BLOCK, HEADS, HEAD_DIM), "bf16"]),
                k_cache,
                (0, 0, 0, 0),
            )
            padded_v = tf.insert_slice(
                tf.zeros(Tensor[(1, ceildiv(CTX, BLOCK) * BLOCK, HEADS, HEAD_DIM), "bf16"]),
                v_cache,
                (0, 0, 0, 0),
            )
            context_size = tf.shape_of(k_cache)[1]
            query_start = context_size - 1
            qh = tf.reshard(q, (1, SEQ, HEADS @ cta.head, HEAD_DIM), "smem")
            qt = tf.transpose(tf.cast(qh, dtype="f32"), perm=(0, 2, 1, 3))
            qs = qt * tf.full_like(qt, value=SCALE)
            template = tf.reduce(qt, axes=(-1,), keepdim=True, kind="sum")
            running_max = tf.full_like(template, value=-1e30)
            running_sum = tf.full_like(template, value=0.0)
            running_out = tf.zeros(Tensor[(1, HEADS @ cta.head, SEQ, HEAD_DIM), "f32", "smem"])

            for window in tf.tile(ceildiv(CTX, BLOCK) * BLOCK, BLOCK):
                kb = tf.reshard(
                    padded_k[:, window, :, :],
                    (1, BLOCK, HEADS @ cta.head, HEAD_DIM),
                    "smem",
                )
                vb = tf.reshard(
                    padded_v[:, window, :, :],
                    (1, BLOCK, HEADS @ cta.head, HEAD_DIM),
                    "smem",
                )
                kt = tf.transpose(kb, perm=(0, 2, 3, 1))
                vt = tf.transpose(vb, perm=(0, 2, 1, 3))
                query_positions = (
                    tf.reshape(tf.arange(Tensor[(SEQ,), "i64", "gmem"]), new_shape=(SEQ, 1))
                    + query_start
                )
                key_positions = (
                    tf.reshape(tf.arange(Tensor[(BLOCK,), "i64", "gmem"]), new_shape=(1, BLOCK))
                    + window
                )
                keep = key_positions <= query_positions
                raw_scores = tf.reshard(
                    tf.matmul(tf.cast(qs, dtype="bf16"), kt, out_dtype="f32"),
                    (1, HEADS @ cta.head, SEQ, BLOCK),
                    "smem",
                )
                scores = tf.where(
                    keep,
                    raw_scores,
                    tf.full_like(raw_scores, value=-1e30),
                )
                block_max = tf.reduce(scores, axes=(-1,), keepdim=True, kind="max")
                next_max = tf.max(running_max, block_max)
                correction = tf.exp(running_max - next_max)
                probabilities = tf.exp(scores - next_max)
                next_sum = running_sum * correction + tf.reduce(
                    probabilities, axes=(-1,), keepdim=True, kind="sum"
                )
                next_out = running_out * correction + tf.reshard(
                    tf.matmul(tf.cast(probabilities, dtype="bf16"), vt, out_dtype="f32"),
                    (1, HEADS @ cta.head, SEQ, HEAD_DIM),
                    "smem",
                )
                running_max = next_max
                running_sum = next_sum
                running_out = next_out

            normalized = running_out / running_sum
            return tf.reshard(
                tf.transpose(tf.cast(normalized, dtype="bf16"), perm=(0, 2, 1, 3)),
                (1, SEQ, HEADS, HEAD_DIM),
                "gmem",
            )

    @attend.specialize(pattern.Range("seq", 2, 4096))
    def prefill(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        k_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v_cache: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ) -> Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"]:
        with Mesh(("cta",), layout=(HEADS,), names=("head",)) as cta:
            padded_q = tf.insert_slice(
                tf.zeros(Tensor[(1, ceildiv(SEQ, BLOCK) * BLOCK, HEADS, HEAD_DIM), "bf16"]),
                q,
                (0, 0, 0, 0),
            )
            qp = tf.reshard(
                padded_q,
                (
                    1,
                    ceildiv(SEQ, BLOCK) * BLOCK,
                    HEADS @ cta.head,
                    HEAD_DIM,
                ),
                "smem",
            )
            output = tf.zeros(Tensor[(1, ceildiv(SEQ, BLOCK) * BLOCK, HEADS, HEAD_DIM), "bf16"])

            for query_start in range(0, ceildiv(SEQ, BLOCK) * BLOCK, BLOCK):
                qb = tf.slice(
                    qp,
                    (0, query_start, 0, 0),
                    sizes=(1, BLOCK, HEADS, HEAD_DIM),
                    strides=(1, 1, 1, 1),
                )
                queries = tf.transpose(tf.cast(qb, dtype="f32"), perm=(0, 2, 1, 3))
                scaled = queries * tf.full_like(queries, value=SCALE)
                template = tf.reduce(queries, axes=(-1,), keepdim=True, kind="sum")
                running_max = tf.full_like(template, value=-1e30)
                running_sum = tf.full_like(template, value=0.0)
                running_out = tf.zeros(
                    Tensor[(1, HEADS @ cta.head, BLOCK, HEAD_DIM), "f32", "smem"]
                )

                for key_start in range(0, ceildiv(SEQ, BLOCK) * BLOCK, BLOCK):
                    kb = tf.slice(
                        qp,
                        (0, key_start, 0, 0),
                        sizes=(1, BLOCK, HEADS, HEAD_DIM),
                        strides=(1, 1, 1, 1),
                    )
                    values = tf.transpose(kb, perm=(0, 2, 1, 3))
                    keys = tf.transpose(values, perm=(0, 1, 3, 2))
                    query_positions = (
                        tf.reshape(
                            tf.arange(Tensor[(BLOCK,), "i64", "gmem"]),
                            new_shape=(BLOCK, 1),
                        )
                        + query_start
                    )
                    key_positions = (
                        tf.reshape(
                            tf.arange(Tensor[(BLOCK,), "i64", "gmem"]),
                            new_shape=(1, BLOCK),
                        )
                        + key_start
                    )
                    keep = key_positions <= query_positions
                    raw_scores = tf.reshard(
                        tf.matmul(tf.cast(scaled, dtype="bf16"), keys, out_dtype="f32"),
                        (1, HEADS @ cta.head, BLOCK, BLOCK),
                        "smem",
                    )
                    scores = tf.where(
                        keep,
                        raw_scores,
                        tf.full_like(raw_scores, value=-1e30),
                    )
                    block_max = tf.reduce(scores, axes=(-1,), keepdim=True, kind="max")
                    next_max = tf.max(running_max, block_max)
                    correction = tf.exp(running_max - next_max)
                    probabilities = tf.exp(scores - next_max)
                    next_sum = running_sum * correction + tf.reduce(
                        probabilities,
                        axes=(-1,),
                        keepdim=True,
                        kind="sum",
                    )
                    next_out = running_out * correction + tf.reshard(
                        tf.matmul(tf.cast(probabilities, dtype="bf16"), values, out_dtype="f32"),
                        (1, HEADS @ cta.head, BLOCK, HEAD_DIM),
                        "smem",
                    )
                    running_max = next_max
                    running_sum = next_sum
                    running_out = next_out

                attended = running_out / running_sum
                block_output = tf.transpose(tf.cast(attended, dtype="bf16"), perm=(0, 2, 1, 3))
                output = tf.insert_slice(output, block_output, (0, query_start, 0, 0))

            return tf.slice(
                output,
                (0, 0, 0, 0),
                sizes=(1, SEQ, HEADS, HEAD_DIM),
                strides=(1, 1, 1, 1),
            )


@module(entry="prefill", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", HEADS),))
class FractionalAttention:
    attention = PrefillDecodeAttention

    @func
    def prefill(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        dummy_k: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        dummy_v: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ):
        query = tf.cast(tf.cast(q, "f32") * 0.125, "bf16")
        dummy = tf.zeros(Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"])
        return attention(query, dummy, dummy)

    @func
    def decode(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        k: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ):
        positions = tf.arange(Tensor[(CTX,), "i64"])
        first = tf.cast(positions == 0, "f32")
        last = tf.cast(positions + 1 == tf.shape_of(k)[1], "f32")
        boost = tf.reshape(first + last, new_shape=(1, CTX, 1, 1))
        query = tf.cast(tf.cast(q, "f32") * 0.125 + 1.0, "bf16")
        key = tf.cast(tf.cast(k, "f32") * 0.125 + boost * 2.0, "bf16")
        value = tf.cast(tf.cast(v, "f32") * 0.125 + boost * 0.5, "bf16")
        return attention(query, key, value)


@module(entry="prefill", target=cpu.Target())
class Reference:
    @func
    def prefill(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        dummy_k: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        dummy_v: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ):
        query = tf.cast(tf.cast(q, "f32") * 0.125, "bf16")
        heads = tf.transpose(tf.cast(query, "f32"), perm=(0, 2, 1, 3))
        scores = tf.matmul(heads, tf.transpose(heads, perm=(0, 1, 3, 2))) * SCALE
        positions = tf.arange(Tensor[(SEQ,), "i64"])
        rows = tf.reshape(positions, new_shape=(SEQ, 1))
        cols = tf.reshape(positions, new_shape=(1, SEQ))
        future = tf.cast(cols > rows, "f32")
        masked = scores - future * 1e30
        weighted = tf.matmul(tf.softmax(masked, axis=-1), heads)
        return tf.cast(tf.transpose(weighted, perm=(0, 2, 1, 3)), "bf16")

    @func
    def decode(
        q: Tensor[(1, SEQ, HEADS, HEAD_DIM), "bf16"],
        k: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
        v: Tensor[(1, CTX, HEADS, HEAD_DIM), "bf16"],
    ):
        positions = tf.arange(Tensor[(CTX,), "i64"])
        first = tf.cast(positions == 0, "f32")
        last = tf.cast(positions + 1 == tf.shape_of(k)[1], "f32")
        boost = tf.reshape(first + last, new_shape=(1, CTX, 1, 1))
        query = tf.cast(tf.cast(q, "f32") * 0.125 + 1.0, "bf16")
        key = tf.cast(tf.cast(k, "f32") * 0.125 + boost * 2.0, "bf16")
        value = tf.cast(tf.cast(v, "f32") * 0.125 + boost * 0.5, "bf16")
        queries = tf.transpose(tf.cast(query, "f32"), perm=(0, 2, 1, 3))
        keys = tf.transpose(tf.cast(key, "f32"), perm=(0, 2, 3, 1))
        values = tf.transpose(tf.cast(value, "f32"), perm=(0, 2, 1, 3))
        scores = tf.matmul(queries, keys) * SCALE
        weighted = tf.matmul(tf.softmax(scores, axis=-1), values)
        return tf.cast(tf.transpose(weighted, perm=(0, 2, 1, 3)), "bf16")


attend = PrefillDecodeAttention.entry_function()

__all__ = [
    "PrefillDecodeAttention",
    "attend",
    "SEQ",
    "CTX",
    "HEADS",
    "HEAD_DIM",
    "BLOCK",
]
