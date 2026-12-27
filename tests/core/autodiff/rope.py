# RUN: gradients %s:Rope --wrt q,k
# RUN: tilefoundry autodiff %s:Rope %t.case54.py --wrt q,k
# RUN: roundtrip %t.case54.py:RopeForward
# RUN: roundtrip %t.case54.py:RopeBackward
# RUN: as_script %t.case54.py:RopeForward %t.case54.py:RopeBackward > %t.printed
# RUN: diff %t.case54.py %t.printed

"""RoPE as the models call it: one input passed twice, one result kept; halves repeat."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Rope:
    @func
    def forward(
        q: Tensor[(1, 4, 2, 6), "f32"], k: Tensor[(1, 4, 2, 6), "f32"], half_cos: Tensor[(8, 3), "f32"],
        half_sin: Tensor[(8, 3), "f32"], pos: Tensor[(4,), "i32"],
    ):
        cos = tf.concat([half_cos, half_cos], axis=-1)
        sin = tf.concat([half_sin, half_sin], axis=-1)
        rq, _ = tf.rope(q, q, cos, sin, pos)
        both = tf.rope(rq, k, cos, sin, pos)
        return both[0] * both[1]
