"""Layer normalization over the 1280 channels of 64 tokens, as in `layer_norm.py`.

Each reduction reads one transposed row of 1280 values per token.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="layer_norm_wide", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def layer_norm_wide(x: Tensor[(1, 1280, 1, 64), "f16", ((1, 1280, 1, 64), (81920, 64, 64, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 1280, 1, 64), "f16", ((1, 1280, 1, 64), (81920, 64, 64, 1)), "smem"])), op=T.ane.load())
            tokens = tf.schedule((xs, tf.empty(Tensor[(1, 64, 1, 1280), "f16", ((1, 64, 1, 1280), (81920, 1280, 1280, 1)), "smem"])), op=T.ane.bypass(perm=(2, 1, 0)))
            mean = tf.schedule((tokens, tf.empty(Tensor[(1, 1, 1, 64), "f16", ((1, 1, 1, 64), (64, 64, 64, 1)), "smem"])), op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, scale=1 / 1280, to_width=True))
            centred = tf.schedule((xs, mean, tf.empty(Tensor[(1, 1280, 1, 64), "f16", ((1, 1280, 1, 64), (81920, 64, 64, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.SUB))
            tokens = tf.schedule((centred, tf.empty(Tensor[(1, 64, 1, 1280), "f16", ((1, 64, 1, 1280), (81920, 1280, 1280, 1)), "smem"])), op=T.ane.bypass(perm=(2, 1, 0)))
            scale = tf.schedule((tokens, tf.empty(Tensor[(1, 1, 1, 64), "f16", ((1, 1, 1, 64), (64, 64, 64, 1)), "smem"])), op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, square=True, scale=1 / 1280, post=T.ane.Post.RSQRT, epsilon=1e-5, to_width=True))
            y = tf.schedule((centred, scale, tf.empty(Tensor[(1, 1280, 1, 64), "f16", ((1, 1280, 1, 64), (81920, 64, 64, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.MUL))
            return tf.schedule((y, tf.empty(Tensor[(1, 1280, 1, 64), "f16", ((1, 1280, 1, 64), (81920, 64, 64, 1)), "gmem"])), op=T.ane.store())
