# RUN: not tilefoundry analyze %s:GqaOnline --dim ctx_len=262145 2>&1 | filecheck %s --check-prefix=UNCOVERED
# RUN: not tilefoundry analyze %s:GqaOnline --dim ctx_len=4104 --dim batch=4 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not tilefoundry check %s:GqaOnline --dim batch=4 --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING
# RUN: evaluate %s:EmptyCache %s:Decode
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=1 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=32 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=37 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=64 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=256 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=4104 --rtol 0.02 --atol 0.02
# RUN: not evaluate %s:Decode %s:Reference --dim ctx_len=4097 2>&1 | filecheck %s --check-prefix=UNALIGNED

# UNCOVERED: 'gqa_online_attend' declares no variant covering ctx_len=262145; its variants cover ctx_len in [0, 4096]; ctx_len in [4097, 262144]
# UNKNOWN: 'gqa_online_attend' has no dimension named ['batch']; the dimensions it reaches are ctx_len (gqa_online_attend){{$}}
# MISSING: error: 'gqa_online_attend' selects a variant on 'ctx_len', which was not given a size
# UNALIGNED: EvalError: {{.*}}op=Reshape: shape {{.*}} is invalid for input of size

"""Online-softmax GQA decode with context-length specialization.

Batch 1 decodes one token while query heads share KV heads. The ``pass``
prototype follows [hir §1.1](docs/spec/hir.md#11-function) and dispatches on a
prior-cache length. Small contexts split query heads across CTAs;
large contexts compute split-KV partials and combine them, admitting the current
token exactly once. Cross-CTA handoff remains lowering work. Nondivisible block
sizes fail closed instead of dropping a tail. The complete Module stays together:
the large-context path calls its helpers; the small-context path shards heads.
"""

from __future__ import annotations

import math

from tilefoundry.dsl import *
from tilefoundry.target import cpu

HEAD_DIM = 128
NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
GQA_GROUP = NUM_Q_HEADS // NUM_KV_HEADS
MAX_CTX = 262144
SMALL_CONTEXT_T = 4096
NUM_CTA = 8
NUM_SPLITS = NUM_CTA

S = 1
C = DimVar("ctx_len", 0, MAX_CTX)
CBLK = C // NUM_SPLITS

_D = HEAD_DIM
_HQ = NUM_Q_HEADS
_HKV = NUM_KV_HEADS
_G = GQA_GROUP
_SCALE = 1.0 / math.sqrt(HEAD_DIM)


@module(entry="gqa_online_attend", target=cpu.Target(), topologies=(Topology("cta", NUM_CTA),))
class GqaOnline:
    """Both decode strategies share context-split helpers on the same ``cta`` level."""

    mesh = Mesh(("cta",), layout=(NUM_CTA,), names=("cta",))

    @func
    def gqa_online_attend(
        q: Tensor[(1, S, _HQ, _D), "bf16"],
        k_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        v_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        k_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
        v_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
    ) -> Tensor[(1, S, _HQ, _D), "bf16"]:

        pass

    @gqa_online_attend.specialize(
        pattern.Range("ctx_len", 0, SMALL_CONTEXT_T),
    )
    def head_on_cta(
        q: Tensor[(1, S, _HQ, _D), "bf16"],
        k_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        v_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        k_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
        v_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
    ) -> Tensor[(1, S, _HQ, _D), "bf16"]:

        with mesh:
            with Mesh(("cta",), layout=(NUM_CTA,)) as cta:
                q_sh = tf.reshard(q, layout=(1, S, _HKV, _G @ cta, _D))
                q_f = tf.cast(q_sh, dtype="f32")
                q_groups = tf.transpose(
                    tf.reshape(q_f, new_shape=(1, S, _HKV, _G, _D)),
                    perm=(0, 1, 3, 2, 4),
                )
                q_s = q_groups * tf.full_like(q_groups, value=_SCALE)
                tmpl = tf.reduce(q_groups, axes=(-1,), keepdim=True, kind="sum")
                m = tf.full_like(tmpl, value=-1e30)
                l = tf.full_like(tmpl, value=0.0)
                o = tf.zeros(Tensor[(1, S, _G, _HKV, _D), "f32", ((1, S, _G @ cta, _HKV, _D), (S * _G * _HKV * _D, _G * _HKV * _D, _HKV * _D, _D, 1))])
                for i in range(C):
                    i_sh = tf.reshard(
                        tf.reshape(i, new_shape=(1,)),
                        layout=(1,),
                        storage="gmem",
                    )
                    k_i = tf.cast(
                        tf.index_select(k_cache, i_sh, dim=1),
                        dtype="f32",
                    )
                    v_i = tf.cast(
                        tf.index_select(v_cache, i_sh, dim=1),
                        dtype="f32",
                    )
                    score = tf.reduce(q_s * k_i, axes=(-1,), keepdim=True, kind="sum")
                    m_new = tf.max(m, score)
                    p = tf.exp(score - m_new)
                    corr = tf.exp(m - m_new)
                    l = l * corr + p
                    o = o * corr + p * v_i
                    m = m_new

                k_n = tf.cast(k_new, dtype="f32")
                v_n = tf.cast(v_new, dtype="f32")
                score_n = tf.reduce(q_s * k_n, axes=(-1,), keepdim=True, kind="sum")
                m_all = tf.max(m, score_n)
                p_n = tf.exp(score_n - m_all)
                corr_n = tf.exp(m - m_all)
                l = l * corr_n + p_n
                o = o * corr_n + p_n * v_n
                grouped = tf.transpose(o / l, perm=(0, 1, 3, 2, 4))
                return tf.cast(
                    tf.reshape(grouped, new_shape=(1, S, _HQ, _D)),
                    dtype="bf16",
                )

    @func
    def _ctx_partials(
        q: Tensor[(1, S, _HQ, _D), "bf16"],
        k_cache: Tensor[(1, C, _HKV, _D), "bf16"],
        v_cache: Tensor[(1, C, _HKV, _D), "bf16"],
    ):

        with Mesh(("cta",), layout=(NUM_CTA,)) as cta:
            k_f = tf.transpose(
                tf.cast(
                    tf.repeat_interleave(
                        tf.reshape(k_cache, new_shape=(1, NUM_SPLITS, CBLK, _HKV, _D)),
                        repeats=_G,
                        axis=3,
                    ),
                    dtype="f32",
                ),
                perm=(0, 3, 1, 2, 4),
            )
            v_f = tf.transpose(
                tf.cast(
                    tf.repeat_interleave(
                        tf.reshape(v_cache, new_shape=(1, NUM_SPLITS, CBLK, _HKV, _D)),
                        repeats=_G,
                        axis=3,
                    ),
                    dtype="f32",
                ),
                perm=(0, 3, 1, 2, 4),
            )
            q_f = tf.cast(q, dtype="f32")
            q_s = q_f * tf.full_like(q_f, value=_SCALE)

            q_e = tf.reshape(q_s, new_shape=(1, S, _HQ, 1, 1, _D))
            k_e = tf.reshape(k_f, new_shape=(1, 1, _HQ, NUM_SPLITS, CBLK, _D))
            v_e = tf.reshape(v_f, new_shape=(1, 1, _HQ, NUM_SPLITS, CBLK, _D))
            scores = tf.reduce(q_e * k_e, axes=(-1,), keepdim=True, kind="sum")
            m_p = tf.reduce(scores, axes=(-2,), keepdim=True, kind="max")
            p = tf.exp(scores - m_p)
            l_p = tf.reduce(p, axes=(-2,), keepdim=True, kind="sum")
            o_p = tf.reduce(p * v_e, axes=(-2,), keepdim=False, kind="sum")
            return (
                tf.reshape(m_p, new_shape=(1, S, _HQ, NUM_SPLITS, 1)),
                tf.reshape(l_p, new_shape=(1, S, _HQ, NUM_SPLITS, 1)),
                o_p,
            )

    @func
    def _ctx_combine(
        m_p: Tensor[(1, S, _HQ, NUM_SPLITS, 1), "f32"],
        l_p: Tensor[(1, S, _HQ, NUM_SPLITS, 1), "f32"],
        o_p: Tensor[(1, S, _HQ, NUM_SPLITS, _D), "f32"],
        q: Tensor[(1, S, _HQ, _D), "bf16"],
        k_new: Tensor[(1, S, _HKV, _D), "bf16"],
        v_new: Tensor[(1, S, _HKV, _D), "bf16"],
    ) -> Tensor[(1, S, _HQ, _D), "bf16"]:

        with Mesh(("cta",), layout=(NUM_CTA,)) as cta:
            m = tf.reduce(m_p, axes=(-2,), keepdim=True, kind="max")
            alpha = tf.exp(m_p - m)
            l = tf.reduce(alpha * l_p, axes=(-2,), keepdim=True, kind="sum")
            o = tf.reduce(alpha * o_p, axes=(-2,), keepdim=False, kind="sum")

            q_f = tf.cast(q, dtype="f32")
            q_s = q_f * tf.full_like(q_f, value=_SCALE)
            k_n = tf.cast(tf.repeat_interleave(k_new, repeats=_G, axis=2), dtype="f32")
            v_n = tf.cast(tf.repeat_interleave(v_new, repeats=_G, axis=2), dtype="f32")
            score_n = tf.reduce(q_s * k_n, axes=(-1,), keepdim=True, kind="sum")
            m_blk = tf.reshape(m, new_shape=(1, S, _HQ, 1))
            l_blk = tf.reshape(l, new_shape=(1, S, _HQ, 1))
            m_all = tf.max(m_blk, score_n)
            corr = tf.exp(m_blk - m_all)
            corr_n = tf.exp(score_n - m_all)
            return tf.cast((o * corr + corr_n * v_n) / (l_blk * corr + corr_n), dtype="bf16")

    @gqa_online_attend.specialize(
        pattern.Range("ctx_len", SMALL_CONTEXT_T + 1, MAX_CTX),
    )
    def ctx_split_kv(
        q: Tensor[(1, S, _HQ, _D), "bf16"],
        k_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        v_cache: Tensor[(1, C, _HKV, _D), "bf16", (1, C, _HKV, _D)],
        k_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
        v_new: Tensor[(1, S, _HKV, _D), "bf16", (1, S, _HKV, _D)],
    ) -> Tensor[(1, S, _HQ, _D), "bf16"]:

        with mesh:
            m_p, l_p, o_p = _ctx_partials(q, k_cache, v_cache)
            return _ctx_combine(m_p, l_p, o_p, q, k_new, v_new)


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", NUM_CTA),))
class Decode:
    """Keep cached values positive so a zero result fails even after 4104-way averaging."""

    online = GqaOnline

    @func
    def run(
        q: Tensor[(1, S, _HQ, _D), "f32"],
        k: Tensor[(1, C, _HKV, _D), "f32"],
        v: Tensor[(1, C, _HKV, _D), "f32"],
        k_new: Tensor[(1, S, _HKV, _D), "f32"],
        v_new: Tensor[(1, S, _HKV, _D), "f32"],
    ):
        q_input = tf.cast(q * 0.1, dtype="bf16")
        k_input = tf.cast(k * 0.1, dtype="bf16")
        v_input = tf.cast(tf.abs(v) * 0.1, dtype="bf16")
        k_new_input = tf.cast(k_new * 0.1, dtype="bf16")
        v_new_input = tf.cast(v_new * 0.1, dtype="bf16")
        result = online(q_input, k_input, v_input, k_new_input, v_new_input)
        return tf.cast(result, dtype="f32")


@module(entry="run", target=cpu.Target())
class Reference:
    """Materialize attention for each group of query heads sharing one KV head.

    Putting the current position first lets both inserts use constant offsets.
    The same permutation of keys and values preserves the attention result.
    """

    @func
    def run(
        q: Tensor[(1, S, _HQ, _D), "f32"],
        k: Tensor[(1, C, _HKV, _D), "f32"],
        v: Tensor[(1, C, _HKV, _D), "f32"],
        k_new: Tensor[(1, S, _HKV, _D), "f32"],
        v_new: Tensor[(1, S, _HKV, _D), "f32"],
    ):
        q_input = tf.cast(q * 0.1, dtype="bf16")
        k_input = tf.cast(k * 0.1, dtype="bf16")
        v_input = tf.cast(tf.abs(v) * 0.1, dtype="bf16")
        k_new_input = tf.cast(k_new * 0.1, dtype="bf16")
        v_new_input = tf.cast(v_new * 0.1, dtype="bf16")
        queries = tf.cast(q_input, dtype="f32")
        zero = tf.zeros(Tensor[(1, C + 1, _HKV, _D), "bf16"])
        keys = tf.insert_slice(tf.insert_slice(zero, k_new_input, (0, 0, 0, 0)), k_input, (0, 1, 0, 0))
        values = tf.insert_slice(tf.insert_slice(zero, v_new_input, (0, 0, 0, 0)), v_input, (0, 1, 0, 0))
        grouped = tf.reshape(queries, new_shape=(1, _HKV, _G, _D))
        by_head = tf.transpose(tf.cast(keys, dtype="f32"), perm=(0, 2, 1, 3))
        scores = tf.matmul(grouped, by_head, b_layout="NK")
        scaled = scores * _SCALE
        probabilities = tf.softmax(scaled, axis=-1)
        result = tf.matmul(probabilities, tf.transpose(tf.cast(values, dtype="f32"), perm=(0, 2, 1, 3)))
        return tf.reshape(result, new_shape=(1, S, _HQ, _D))


@module(entry="run", target=cpu.Target())
class EmptyCache:
    """At the first step each query takes its only value, with weight one.

    The static signature supplies concrete arguments to Decode, so the
    evaluator must dispatch the prototype from their shapes without --dim.
    """

    @func
    def run(
        q: Tensor[(1, S, _HQ, _D), "f32"],
        k: Tensor[(1, 0, _HKV, _D), "f32"],
        v: Tensor[(1, 0, _HKV, _D), "f32"],
        k_new: Tensor[(1, S, _HKV, _D), "f32"],
        v_new: Tensor[(1, S, _HKV, _D), "f32"],
    ):
        current = tf.cast(v_new * 0.1, dtype="bf16")
        return tf.cast(tf.repeat_interleave(current, repeats=_G, axis=2), dtype="f32")
