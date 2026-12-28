# RUN: not as_script %s:ConvStridedGrouped 2>&1 | filecheck %s

# CHECK: VerifyError:
# CHECK: stride (2,2) is outside the decoded convolution forms

from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class ConvStridedGrouped:
    """A convolution with a stride of 2, two groups and a bias."""

    @func
    def main(
        x: Tensor[(1, 4, 6, 6), "f16", ((1, 4, 6, 6), (144, 36, 6, 1)), "gmem"],
        w: Tensor[(6, 2, 3, 3), "f16", ((6, 2, 3, 3), (18, 9, 3, 1)), "gmem"],
        b: Tensor[(6,), "f16", ((6,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 4, 6, 6), "f16", ((1, 4, 6, 6), (144, 36, 6, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule(
                (xs, w, tf.empty(Tensor[(1, 6, 3, 3), "f16", ((1, 6, 3, 3), (54, 9, 3, 1)), "smem"]), b),
                op=T.ane.conv(stride=(2, 2), padding=(1, 1), groups=2),
            )
            return tf.schedule((y, tf.empty(Tensor[(1, 6, 3, 3), "f16", ((1, 6, 3, 3), (54, 9, 3, 1)), "gmem"])), op=T.ane.store())
