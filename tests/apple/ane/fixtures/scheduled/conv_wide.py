"""Convolutions over more than 64 output channels, stored into channel windows of one output.

A 1x1 convolution with a bias widens 32 channels to 640, which each coefficient lane
computes in three passes; a 1x1 convolution narrows that result from L2 back to 32
channels. The same wide convolution writes its result out, and a 3x3 convolution that
zero-pads by one widens the source to 128 channels.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="conv_wide", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def conv_wide(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (16384, 512, 32, 1)), "gmem"],
        wide: ConstTensor[(640, 32, 1, 1), "f16", ((640, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        b: ConstTensor[(640,), "f16", ((640,), (1,)), "gmem"],
        down: ConstTensor[(32, 640, 1, 1), "f16", ((32, 640, 1, 1), (640, 1, 1, 1)), "gmem"],
        padded: ConstTensor[(128, 32, 3, 3), "f16", ((128, 32, 3, 3), (288, 9, 3, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            out = tf.empty(Tensor[(1, 800, 16, 16), "f16", ((1, 800, 16, 16), (409600, 512, 32, 1)), "gmem"])
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule((xs, wide, tf.empty(Tensor[(1, 640, 16, 16), "f16", ((1, 640, 16, 16), (163840, 256, 16, 1)), "smem"]), b), op=T.ane.conv())
            d = tf.schedule((y, down, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.conv())
            tile = tf.schedule((d, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (409600, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 640, 0, 0))
            y = tf.schedule((xs, wide, tf.empty(Tensor[(1, 640, 16, 16), "f16", ((1, 640, 16, 16), (163840, 256, 16, 1)), "smem"]), b), op=T.ane.conv())
            tile = tf.schedule((y, tf.empty(Tensor[(1, 640, 16, 16), "f16", ((1, 640, 16, 16), (409600, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 0, 0, 0))
            z = tf.schedule((xs, padded, tf.empty(Tensor[(1, 128, 16, 16), "f16", ((1, 128, 16, 16), (32768, 256, 16, 1)), "smem"])), op=T.ane.conv(padding=(1, 1)))
            tile = tf.schedule((z, tf.empty(Tensor[(1, 128, 16, 16), "f16", ((1, 128, 16, 16), (409600, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 672, 0, 0))
            return out
