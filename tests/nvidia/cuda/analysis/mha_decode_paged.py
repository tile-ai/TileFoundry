# RUN: analyze %s:Batch2Page256.mha_decode_paged --cli-source %s:Batch2Page256.mha_decode_paged | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:LongerCache.mha_decode_paged --cli-source %s:LongerCache.mha_decode_paged | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:ShorterCache.mha_decode_paged --cli-source %s:ShorterCache.mha_decode_paged | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: analyze %s:SingleTokenPage128.mha_decode_paged --cli-source %s:SingleTokenPage128.mha_decode_paged | filecheck %s --check-prefix=CASE3 --match-full-lines

# RUN: tilefoundry analyze %s:ShorterCache --performance --topology cta | filecheck %s --check-prefix=SMALLER0

# SMALLER0: predicted-ns=737{{\b}}

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 4196400
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 49664
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 16384
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 3146784
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 24840
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 8192
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.performance.timeline.end_ns = 1448
# CASE1: functions[0].function_records.performance.timeline.start_ns = 0
# CASE1: functions[0].function_records.performance.timeline.stride_ns = 0
# CASE1: functions[0].function_records.performance.timeline.trips = 1

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1573920
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 12548
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 4096
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3: allocation_over_bound = []
# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE3: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 6295584
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE3-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 49672
# CASE3-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE3-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 16384
# CASE3-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Paged multi-head-attention decode, at each of its four manifest workloads.

From `tileops-loop-state-v2/round-2-mha-decode-paged`, whose `authored_hir.py`
hashes to sha256 e4f1c9ddb591adefebf3bf76c78ba627f4f17ad4ab4c256d4e297cc2a4bc14d5
and whose `findings.json` hashes to
sha256 41bdc13b13927159c9a83a4d82205f9415aeb75b9d835f29a2fb5490bcdb4c79. Nothing
here reads that round. There the four shapes came from an environment variable,
which a corpus cannot be asked: a fixture whose shape depends on the environment
is a different program on every machine. They are four Modules over one builder.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_WAVE = 128


def _splits(batch: int, heads: int, kv: int) -> int:
    return max(1, min(_WAVE // (batch * heads), kv))


def _built(batch: int, heads: int, kv: int, dim: int, page: int, dtype: str):
    """One workload's Module, at the extents that workload states.

    A closure rather than four transcriptions: the manifest's four rows differ in
    five numbers and nothing else. One CTA per (sequence, head, KV split), each
    staging its KV rows in `smem` where TMA delivers them, reading them into
    `rmem` to do the arithmetic, and settling the split it reduced over on the
    return to `gmem`. Everything is authored inside the mesh because the paging
    arithmetic is part of the program; the finer slice a lane owns is not stated
    here at all, which is what `performance_findings.Levels` is about.
    """
    pages = -(-kv // page)
    split = _splits(batch, heads, kv)
    scale = dim**-0.5
    masked = -1.0e30

    @module(
        entry="mha_decode_paged",
        target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", batch * heads * split),),
    )
    class MhaDecodePaged:
        @func
        def mha_decode_paged(
            q: Tensor[(batch, 1, heads, dim), dtype],
            k: Tensor[(kv, heads, dim), dtype],
            v: Tensor[(kv, heads, dim), dtype],
            real_seqlen_kv: Tensor[(batch,), "i32"],
            block_table: Tensor[(batch, pages), "i32"],
        ) -> Tensor[(batch, 1, heads, dim), dtype]:
            with Mesh(
                ("cta",),
                layout=(batch, heads, split),
                names=("seq", "head", "split"),
            ) as cta:
                k_cache = tf.reshard(k, (kv, heads, dim), "gmem")
                v_cache = tf.reshard(v, (kv, heads, dim), "gmem")
                table = tf.reshard(block_table, (batch, pages), "gmem")
                lengths = tf.reshard(real_seqlen_kv, (batch,), "gmem")
                q_placed = tf.reshard(q, (batch, 1, heads, dim), "gmem")

                gathered = tf.reshape(table, new_shape=(batch * pages,))
                k_logical = tf.reshape(
                    tf.index_select(
                        tf.reshape(k_cache, new_shape=(pages, page, heads, dim)),
                        gathered,
                        dim=0,
                    ),
                    new_shape=(batch, 1, kv, heads, dim),
                )
                v_logical = tf.reshape(
                    tf.index_select(
                        tf.reshape(v_cache, new_shape=(pages, page, heads, dim)),
                        gathered,
                        dim=0,
                    ),
                    new_shape=(batch, 1, kv, heads, dim),
                )
                q_rows = tf.reshape(q_placed, new_shape=(batch, 1, 1, heads, dim))

                k_tile = tf.reshard(
                    k_logical,
                    (batch @ cta.seq, 1, kv @ cta.split, heads @ cta.head, dim),
                    "smem",
                )
                v_tile = tf.reshard(
                    v_logical,
                    (batch @ cta.seq, 1, kv @ cta.split, heads @ cta.head, dim),
                    "smem",
                )

                q_reg = tf.reshard(
                    q_rows, (batch @ cta.seq, 1, 1, heads @ cta.head, dim), "rmem"
                )
                k_reg = tf.reshard(
                    k_tile,
                    (batch @ cta.seq, 1, kv @ cta.split, heads @ cta.head, dim),
                    "rmem",
                )
                v_reg = tf.reshard(
                    v_tile,
                    (batch @ cta.seq, 1, kv @ cta.split, heads @ cta.head, dim),
                    "rmem",
                )

                q32 = tf.cast(q_reg, dtype="f32")
                k32 = tf.cast(k_reg, dtype="f32")
                v32 = tf.cast(v_reg, dtype="f32")
                raw = tf.reduce(q32 * k32, axes=(-1,), keepdim=True, kind="sum")
                score = raw * tf.full_like(raw, value=scale)

                position = tf.reshard(
                    tf.reshape(
                        tf.arange(type=Tensor[(kv,), "i32"]),
                        new_shape=(1, 1, kv, 1, 1),
                    ),
                    (1, 1, kv @ cta.split, 1, 1),
                    "rmem",
                )
                length = tf.reshard(
                    tf.reshape(lengths, new_shape=(batch, 1, 1, 1, 1)),
                    (batch @ cta.seq, 1, 1, 1, 1),
                    "rmem",
                )
                live = tf.where(
                    tf.cmp_lt(position, length),
                    score,
                    tf.full_like(score, value=masked),
                )

                peak = tf.reshard(
                    tf.reduce(live, axes=(-3,), keepdim=True, kind="max"),
                    (batch @ cta.seq, 1, 1, heads @ cta.head, 1),
                    "rmem",
                )
                weight = tf.exp(live - peak)
                total = tf.reshard(
                    tf.reduce(weight, axes=(-3,), keepdim=False, kind="sum"),
                    (batch @ cta.seq, 1, heads @ cta.head, 1),
                    "rmem",
                )
                blended = tf.reshard(
                    tf.reduce(weight * v32, axes=(-3,), keepdim=False, kind="sum"),
                    (batch @ cta.seq, 1, heads @ cta.head, dim),
                    "rmem",
                )
                out = tf.cast(blended / total, dtype=dtype)

                return tf.reshard(
                    out, (batch @ cta.seq, 1, heads @ cta.head, dim), "gmem"
                )

    return MhaDecodePaged


SingleTokenPage128 = _built(1, 16, 512, 128, 128, "f16")
Batch2Page256 = _built(2, 8, 1024, 64, 256, "f16")
LongerCache = _built(1, 8, 1024, 64, 256, "f16")
ShorterCache = _built(1, 8, 512, 64, 256, "f16")

CACHE_PAIR = (ShorterCache, LongerCache)
