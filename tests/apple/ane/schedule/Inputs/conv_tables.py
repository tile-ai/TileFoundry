"""Lookup-table activations of convolutions whose results sweep [-12, 12].

Four 1x1 convolutions with identity weights pass the source unchanged into the GELU,
tanh, SiLU and sigmoid tables, so their results sample each table between its samples
and on both lines and bounds. A 1x1 convolution with a bias widens the source to 640
channels into the GELU table; its lanes hold the table, then each pass's bias words
and weights.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="conv_tables", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def conv_tables(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (16384, 512, 32, 1)), "gmem"],
        gelu: ConstTensor[(32, 32, 1, 1), "f16", ((32, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        tanh: ConstTensor[(32, 32, 1, 1), "f16", ((32, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        silu: ConstTensor[(32, 32, 1, 1), "f16", ((32, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        sigmoid: ConstTensor[(32, 32, 1, 1), "f16", ((32, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        wide: ConstTensor[(640, 32, 1, 1), "f16", ((640, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
        b: ConstTensor[(640,), "f16", ((640,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            out = tf.empty(Tensor[(1, 768, 16, 16), "f16", ((1, 768, 16, 16), (393216, 512, 32, 1)), "gmem"])
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule((xs, gelu, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (393216, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 0, 0, 0))
            y = tf.schedule((xs, tanh, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.conv(nonlinear=T.ane.Nonlinear.TANH))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (393216, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 32, 0, 0))
            y = tf.schedule((xs, silu, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.conv(nonlinear=T.ane.Nonlinear.SILU))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (393216, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 64, 0, 0))
            y = tf.schedule((xs, sigmoid, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"])), op=T.ane.conv(nonlinear=T.ane.Nonlinear.SIGMOID))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (393216, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 96, 0, 0))
            y = tf.schedule((xs, wide, tf.empty(Tensor[(1, 640, 16, 16), "f16", ((1, 640, 16, 16), (163840, 256, 16, 1)), "smem"]), b), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            tile = tf.schedule((y, tf.empty(Tensor[(1, 640, 16, 16), "f16", ((1, 640, 16, 16), (393216, 512, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 128, 0, 0))
            return out
