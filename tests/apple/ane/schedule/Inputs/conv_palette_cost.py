"""One small convolution for each palette width, with the same fp16 activations."""

from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="convolve", target=ane.Target(), topologies=(Topology("engine", 1),))
class PaletteCost:
    @func
    def convolve(
        x: Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "gmem"],
        w4: ConstTensor[(16, 16, 1, 1), "f16p4"],
        w6: ConstTensor[(16, 16, 1, 1), "f16p6"],
        w8: ConstTensor[(16, 16, 1, 1), "f16p8"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "smem"])), op=T.ane.load())
            y4 = tf.schedule((xs, w4, tf.empty(Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "smem"])), op=T.ane.conv())
            y6 = tf.schedule((y4, w6, tf.empty(Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "smem"])), op=T.ane.conv())
            y8 = tf.schedule((y6, w8, tf.empty(Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "smem"])), op=T.ane.conv())
            return tf.schedule((y8, tf.empty(Tensor[(1, 16, 1, 16), "f16", ((1, 16, 1, 16), (256, 16, 16, 1)), "gmem"])), op=T.ane.store())
