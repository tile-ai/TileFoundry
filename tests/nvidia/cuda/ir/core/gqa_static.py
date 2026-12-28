# RUN: roundtrip %s:static_online_attend > %t.py
# RUN: filecheck %s --input-file %t.py --check-prefix=LOOP --strict-whitespace
# RUN: filecheck %s --input-file %t.py --check-prefix=CARRY --strict-whitespace

# LOOP-NOT:{{^ +for }}
# LOOP:target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
# LOOP-NOT:{{^ +for }}
# LOOP:for {{[a-z_][a-z_0-9]*}} in range(4096):{{$}}
# LOOP-NOT:{{^ +for }}
# LOOP-NOT:{{^ {16}(?![lmo] = )[a-z_][a-z_0-9]* = [a-z_][a-z_0-9]*$}}

# CARRY-DAG:{{^ {16}(?=[lmo])}}l = {{[a-z_][a-z_0-9]*$}}
# CARRY-DAG:{{^ {16}(?=[lmo])}}m = {{[a-z_][a-z_0-9]*$}}
# CARRY-DAG:{{^ {16}(?=[lmo])}}o = {{[a-z_][a-z_0-9]*$}}

"""Fixed-shape online-softmax GQA attention scan, for the CTA-partitioning tests.

Every extent is a literal because a partition plan counts concrete elements.
The Mesh binding is deliberately unused and the literal-shape reshard names no
mesh axis: these tests choose a partition rather than read an authored one.
The printer emits each loop-carried assignment as a final name-to-name update.
"""

from __future__ import annotations

import math

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

S = 1
C = 4096
NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
GQA_GROUP = NUM_Q_HEADS // NUM_KV_HEADS
SCALE = 1.0 / math.sqrt(HEAD_DIM)


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
def static_online_attend(
    q: Tensor[(1, S, NUM_Q_HEADS, HEAD_DIM), "bf16"],
    k_cache: Tensor[(1, C, NUM_KV_HEADS, HEAD_DIM), "bf16"],
    v_cache: Tensor[(1, C, NUM_KV_HEADS, HEAD_DIM), "bf16"],
) -> Tensor[(1, S, NUM_Q_HEADS, HEAD_DIM), "bf16"]:
    with Mesh(("cta",), layout=(132,)) as cta:
        q_sh = tf.reshard(q, layout=(1, S, NUM_Q_HEADS, HEAD_DIM))
        q_f = tf.cast(q_sh, dtype="f32")
        q_s = q_f * tf.full_like(q_f, value=SCALE)
        tmpl = tf.reduce(
            q_f,
            axes=(-1,),
            keepdim=True,
            kind="sum",
        )
        m = tf.full_like(tmpl, value=-1e30)
        l = tf.full_like(tmpl, value=0.0)
        o = tf.full_like(q_f, value=0.0)
        for i in range(4096):
            k_i = tf.reshape(
                tf.cast(
                    tf.repeat_interleave(
                        tf.reshape(
                            tf.index_select(k_cache, tf.reshape(i, new_shape=(1,)), dim=1),
                            new_shape=(1, NUM_KV_HEADS, HEAD_DIM),
                        ),
                        repeats=GQA_GROUP,
                        axis=1,
                    ),
                    dtype="f32",
                ),
                new_shape=(1, 1, NUM_Q_HEADS, HEAD_DIM),
            )
            v_i = tf.reshape(
                tf.cast(
                    tf.repeat_interleave(
                        tf.reshape(
                            tf.index_select(v_cache, tf.reshape(i, new_shape=(1,)), dim=1),
                            new_shape=(1, NUM_KV_HEADS, HEAD_DIM),
                        ),
                        repeats=GQA_GROUP,
                        axis=1,
                    ),
                    dtype="f32",
                ),
                new_shape=(1, 1, NUM_Q_HEADS, HEAD_DIM),
            )
            score = tf.reduce(
                q_s * k_i,
                axes=(-1,),
                keepdim=True,
                kind="sum",
            )
            m_new = tf.max(m, score)
            p = tf.exp(score - m_new)
            corr = tf.exp(m - m_new)
            l = l * corr + p
            o = o * corr + p * v_i
            m = m_new
        return tf.cast(o / l, dtype="bf16")


__all__ = ["static_online_attend"]
