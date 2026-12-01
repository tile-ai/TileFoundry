"""H14 W641 followed by eight sparse output-channel windows."""

from tilefoundry.dsl import ConstTensor, Mesh, T, Tensor, Topology, func, module, tf
from tilefoundry.ir.types import Layout
from tilefoundry_apple import ane

XI, MI, WI, OI = (1, 128, 1, 643), (1, 1280, 1, 641), (1, 160, 1, 320), (1, 1280, 1, 320)
Input = Tensor[XI, "f16", Layout(XI, (86016, 672, 672, 1)), "gmem"]
LocalIn = Tensor[XI, "f16", Layout(XI, (82944, 648, 648, 1)), "smem"]
Middle = Tensor[MI, "f16", Layout(MI, (829440, 648, 648, 1)), "smem"]
WindowOut = Tensor[WI, "f16", Layout(WI, (51200, 320, 320, 1)), "gmem"]
LocalOut = Tensor[WI, "f16", Layout(WI, (51200, 320, 320, 1)), "smem"]
Output = Tensor[OI, "f16", Layout(OI, (409600, 320, 320, 1)), "gmem"]
gelu = T.ane.Nonlinear.GELU
second = T.ane.conv(stride=(2, 2), nonlinear=gelu)


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def main(x: Input, w1: ConstTensor[(1280, 128, 1, 3), "f16p6"],
             b1: ConstTensor[(1280,), "f16"], w2: ConstTensor[(1280, 1280, 1, 3), "f16p6"],
             b2: ConstTensor[(1280,), "f16"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            staged = tf.schedule((x, tf.empty(LocalIn)), op=T.ane.load())
            mid = tf.schedule((staged, w1, tf.empty(Middle), b1), op=T.ane.conv(nonlinear=gelu))
            out = tf.empty(Output)
            c0 = tf.schedule((mid, w2[1120:1280, :, :, :], tf.empty(LocalOut), b2[1120:1280]), op=second)
            g0 = tf.schedule((c0, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g0, (0, 1120, 0, 0))
            c1 = tf.schedule((mid, w2[960:1120, :, :, :], tf.empty(LocalOut), b2[960:1120]), op=second)
            g1 = tf.schedule((c1, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g1, (0, 960, 0, 0))
            c2 = tf.schedule((mid, w2[800:960, :, :, :], tf.empty(LocalOut), b2[800:960]), op=second)
            g2 = tf.schedule((c2, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g2, (0, 800, 0, 0))
            c3 = tf.schedule((mid, w2[640:800, :, :, :], tf.empty(LocalOut), b2[640:800]), op=second)
            g3 = tf.schedule((c3, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g3, (0, 640, 0, 0))
            c4 = tf.schedule((mid, w2[480:640, :, :, :], tf.empty(LocalOut), b2[480:640]), op=second)
            g4 = tf.schedule((c4, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g4, (0, 480, 0, 0))
            c5 = tf.schedule((mid, w2[320:480, :, :, :], tf.empty(LocalOut), b2[320:480]), op=second)
            g5 = tf.schedule((c5, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g5, (0, 320, 0, 0))
            c6 = tf.schedule((mid, w2[160:320, :, :, :], tf.empty(LocalOut), b2[160:320]), op=second)
            g6 = tf.schedule((c6, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g6, (0, 160, 0, 0))
            c7 = tf.schedule((mid, w2[0:160, :, :, :], tf.empty(LocalOut), b2[0:160]), op=second)
            g7 = tf.schedule((c7, tf.empty(WindowOut)), op=T.ane.store())
            out = tf.insert_slice(out, g7, (0, 0, 0, 0))
            return out
