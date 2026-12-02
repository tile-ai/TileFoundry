"""A sum and a root mean square over four rows of 64, stored into two channel windows.

The engine adds each unit of 8 columns over the four rows, then the units in fp32.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="reduce_rows", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def reduce_rows(x: Tensor[(1, 32, 4, 64), "f16", ((1, 32, 4, 64), (8192, 256, 64, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            out = tf.empty(Tensor[(1, 64, 1, 1), "f16", ((1, 64, 1, 1), (2048, 32, 32, 1)), "gmem"])
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 4, 64), "f16", ((1, 32, 4, 64), (8192, 256, 64, 1)), "smem"])), op=T.ane.load())
            r = tf.schedule((xs, tf.empty(Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (256, 8, 8, 1)), "smem"])), op=T.ane.reduce(axes=(2, 3), keepdim=True, kind=ReduceKind.SUM))
            tile = tf.schedule((r, tf.empty(Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (2048, 32, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 0, 0, 0))
            r = tf.schedule((xs, tf.empty(Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (256, 8, 8, 1)), "smem"])), op=T.ane.reduce(axes=(2, 3), keepdim=True, kind=ReduceKind.SUM, square=True, scale=1 / 256, post=T.ane.Post.RSQRT))
            tile = tf.schedule((r, tf.empty(Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (2048, 32, 32, 1)), "gmem"])), op=T.ane.store())
            out = tf.insert_slice(out, tile, (0, 32, 0, 0))
            return out
