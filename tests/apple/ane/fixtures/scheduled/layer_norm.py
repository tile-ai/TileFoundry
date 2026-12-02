"""Layer normalization over the 32 channels of 64 tokens, kept in L2 between the load and the store.

A pass-through turns the tokens into channels; a reduction over the width lays the mean of
every token along one row, and a subtraction applies it to every channel. The centred map
turns again, and a reduction of its squares gives every token's reciprocal standard
deviation along one row, which a multiplication applies to every channel.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="layer_norm", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def layer_norm(x: Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.load())
            tokens = tf.schedule((xs, tf.empty(Tensor[(1, 64, 1, 32), "f16", ((1, 64, 1, 32), (2048, 32, 32, 1)), "smem"])), op=T.ane.bypass(perm=(2, 1, 0)))
            mean = tf.schedule((tokens, tf.empty(Tensor[(1, 1, 1, 64), "f16", ((1, 1, 1, 64), (64, 64, 64, 1)), "smem"])), op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, scale=1 / 32, to_width=True))
            centred = tf.schedule((xs, mean, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.SUB))
            tokens = tf.schedule((centred, tf.empty(Tensor[(1, 64, 1, 32), "f16", ((1, 64, 1, 32), (2048, 32, 32, 1)), "smem"])), op=T.ane.bypass(perm=(2, 1, 0)))
            scale = tf.schedule((tokens, tf.empty(Tensor[(1, 1, 1, 64), "f16", ((1, 1, 1, 64), (64, 64, 64, 1)), "smem"])), op=T.ane.reduce(axes=(3,), keepdim=True, kind=ReduceKind.SUM, square=True, scale=1 / 32, post=T.ane.Post.RSQRT, epsilon=1e-5, to_width=True))
            y = tf.schedule((centred, scale, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.MUL))
            return tf.schedule((y, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "gmem"])), op=T.ane.store())
