"""A tuple-returning Op whose backward reads only its second field."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class TopkField:
    @func
    def forward(x: Tensor[(4, 6), "f32"], b: Tensor[(4, 2), "f32"]):
        pair = tf.topk(x, k=2, axis=-1)
        return pair[0] + b
