"""PE affine with products that round twice in the fp16 subnormal range."""

from tilefoundry.dsl import *
from tilefoundry.ir.types import Layout
from tilefoundry_apple import ane


SHAPE = (1, 32, 1, 64)
LAYOUT = Layout(SHAPE, (2048, 64, 64, 1))


@module(entry="affine", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def affine(
        x: Tensor[SHAPE, "f16", LAYOUT, "gmem"],
        gain: Tensor[SHAPE, "f16", LAYOUT, "gmem"],
        bias: Tensor[SHAPE, "f16", LAYOUT, "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "smem"])), op=T.ane.load())
            gs = tf.schedule((gain, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "smem"])), op=T.ane.load())
            bs = tf.schedule((bias, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "smem"])), op=T.ane.load())
            p = tf.schedule((xs, gs, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "smem"])),
                            op=T.ane.binary(kind=BinaryKind.MUL))
            a = tf.schedule((p, bs, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "smem"])),
                            op=T.ane.binary(kind=BinaryKind.ADD))
            return tf.schedule((a, tf.empty(Tensor[SHAPE, "f16", LAYOUT, "gmem"])), op=T.ane.store())
