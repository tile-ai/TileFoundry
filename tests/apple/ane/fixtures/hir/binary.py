"""Element-wise add, subtract, multiply, minimum and maximum offered to ANE.

ANE accepts broadcasting a single channel and refuses spatial broadcasting, division and fp32.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_binary", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_binary(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        y: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        c: Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (32, 1, 1, 1)), "smem"],
        channel: Tensor[(1, 1, 16, 16), "f16", ((1, 1, 16, 16), (256, 256, 16, 1)), "smem"],
        xs: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        ys: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            added = tf.add(x, y)
            subtracted = tf.sub(x, y)
            multiplied = tf.mul(x, y)
            smaller = tf.min(x, y)
            larger = tf.max(x, y)
            divided = tf.div(x, y)
            broadcast = tf.add(x, c)
            channel_broadcast = tf.add(x, channel)
            single = tf.add(xs, ys)
            return added, subtracted, multiplied, smaller, larger, divided, broadcast, channel_broadcast, single
