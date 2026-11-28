"""The ffn_tile feed-forward tile with 4-bit palettized weights: x + fc2(gelu(fc1(x))).

Each weight constant holds at most 16 distinct values, so every coefficient lane leads with
their palette and stores a 4-bit index per weight. A quarter of the fp16 lane bytes lets
fc1 widen in 4 windows of 1280 outputs and fc2 narrow in 4 windows of 320,
each within the 64 KiB lane; the L2 tensors and the residual sum are those of ffn_tile.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="ffn_tile_palette", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def ffn_tile_palette(
        x: Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "gmem"],
        w1: ConstTensor[(5120, 1280, 1, 1), "f16", ((5120, 1280, 1, 1), (1280, 1, 1, 1)), "gmem"],
        b1: ConstTensor[(5120,), "f16", ((5120,), (1,)), "gmem"],
        w2: ConstTensor[(1280, 5120, 1, 1), "f16", ((1280, 5120, 1, 1), (5120, 1, 1, 1)), "gmem"],
        b2: ConstTensor[(1280,), "f16", ((1280,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])), op=T.ane.load())
            h = tf.empty(Tensor[(1, 5120, 1, 128), "f16", ((1, 5120, 1, 128), (655360, 128, 128, 1)), "smem"])
            y = tf.schedule((xs, w1[0:1280, :, :, :], tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"]), b1[0:1280]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU, palette_bits=4))
            h = tf.insert_slice(h, y, (0, 0, 0, 0))
            y = tf.schedule((xs, w1[1280:2560, :, :, :], tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"]), b1[1280:2560]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU, palette_bits=4))
            h = tf.insert_slice(h, y, (0, 1280, 0, 0))
            y = tf.schedule((xs, w1[2560:3840, :, :, :], tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"]), b1[2560:3840]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU, palette_bits=4))
            h = tf.insert_slice(h, y, (0, 2560, 0, 0))
            y = tf.schedule((xs, w1[3840:5120, :, :, :], tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"]), b1[3840:5120]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU, palette_bits=4))
            h = tf.insert_slice(h, y, (0, 3840, 0, 0))
            f = tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])
            y = tf.schedule((h, w2[0:320, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b2[0:320]), op=T.ane.conv(palette_bits=4))
            f = tf.insert_slice(f, y, (0, 0, 0, 0))
            y = tf.schedule((h, w2[320:640, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b2[320:640]), op=T.ane.conv(palette_bits=4))
            f = tf.insert_slice(f, y, (0, 320, 0, 0))
            y = tf.schedule((h, w2[640:960, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b2[640:960]), op=T.ane.conv(palette_bits=4))
            f = tf.insert_slice(f, y, (0, 640, 0, 0))
            y = tf.schedule((h, w2[960:1280, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b2[960:1280]), op=T.ane.conv(palette_bits=4))
            f = tf.insert_slice(f, y, (0, 960, 0, 0))
            z = tf.schedule((f, xs, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.ADD))
            return tf.schedule((z, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "gmem"])), op=T.ane.store())
