"""A 3x3 convolution from 64 to 1024 channels scheduled in two windows of 512 output channels.

The whole convolution would give each coefficient lane 72 KiB, above the 64 KiB a lane
holds, so each task convolves the source with one window of the weight and of the bias
and stores into its channel window of the output.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="conv_split", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def conv_split(
        x: Tensor[(1, 64, 16, 16), "f16", ((1, 64, 16, 16), (32768, 512, 32, 1)), "gmem"],
        w: ConstTensor[(1024, 64, 3, 3), "f16", ((1024, 64, 3, 3), (576, 9, 3, 1)), "gmem"],
        b: ConstTensor[(1024,), "f16", ((1024,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            out = tf.empty(Tensor[(1, 1024, 16, 16), "f16", ((1, 1024, 16, 16), (524288, 512, 32, 1)), "gmem"])
            xs = tf.schedule((x, tf.empty(Tensor[(1, 64, 16, 16), "f16", ((1, 64, 16, 16), (16384, 256, 16, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule((xs, w[0:512, :, :, :], tf.empty(Tensor[(1, 512, 16, 16), "f16", ((1, 512, 16, 16), (131072, 256, 16, 1)), "smem"]), b[0:512]), op=T.ane.conv(padding=(1, 1)))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 512, 16, 16), "f16", ((1, 512, 16, 16), (524288, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 0, 0, 0))
            y = tf.schedule((xs, w[512:1024, :, :, :], tf.empty(Tensor[(1, 512, 16, 16), "f16", ((1, 512, 16, 16), (131072, 256, 16, 1)), "smem"]), b[512:1024]), op=T.ane.conv(padding=(1, 1)))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 512, 16, 16), "f16", ((1, 512, 16, 16), (524288, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 512, 0, 0))
            return out
