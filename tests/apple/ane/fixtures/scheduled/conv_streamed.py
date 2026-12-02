"""One 6-bit 1280-to-5120 GELU convolution with a streamed coefficient block."""

from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="conv_streamed", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def conv_streamed(
        x: Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "gmem"],
        w: ConstTensor[(5120, 1280, 1, 1), "f16p6"],
        b: ConstTensor[(5120,), "f16"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])), op=T.ane.load())
            ys = tf.schedule(
                (xs, w, tf.empty(Tensor[(1, 5120, 1, 128), "f16",
                                       ((1, 5120, 1, 128), (655360, 128, 128, 1)), "smem"]), b),
                op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU),
            )
            return tf.schedule((ys, tf.empty(Tensor[(1, 5120, 1, 128), "f16", ((1, 5120, 1, 128), (655360, 128, 128, 1)), "gmem"])), op=T.ane.store())
