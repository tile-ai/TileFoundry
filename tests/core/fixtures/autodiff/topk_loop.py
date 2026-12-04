"""A loop whose tuple-returning Op stacks only the field the backward reads."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class TopkLoop:
    @func
    def forward(x: Tensor[(4, 4), "f32"], w: Tensor[(4, 4), "f32"]):
        h = x
        for _ in range(3):
            pair = tf.topk(h, k=4, axis=-1)
            h = pair[0] + w
        return h
