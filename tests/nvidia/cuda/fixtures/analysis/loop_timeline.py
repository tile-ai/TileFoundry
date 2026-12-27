"""Serial loops followed by a consumer of their result."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="single",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class LoopTimeline:
    @func
    def single(x: Tensor[(8, 16), "f32"]):
        for _ in range(3):
            x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def contiguous(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def separated(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
            x = tf.mul(x, x)
        return tf.mul(x, x)
