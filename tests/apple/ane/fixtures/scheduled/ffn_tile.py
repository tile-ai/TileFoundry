"""A Whisper feed-forward tile of 128 tokens kept in L2: x + fc2(gelu(fc1(x))).

fc1 widens the 1280 channels to 5120 in 16 windows of 320 output channels and fc2
narrows them back in 20 windows of 64, so each coefficient lane stays within 64 KiB.
Every window writes its channel window of one L2 tensor; fc2 reads the whole intermediate
from L2, and the residual sum is the only result written out.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="ffn_tile", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def ffn_tile(
        x: Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "gmem"],
        w1: ConstTensor[(5120, 1280, 1, 1), "f16", ((5120, 1280, 1, 1), (1280, 1, 1, 1)), "gmem"],
        b1: ConstTensor[(5120,), "f16", ((5120,), (1,)), "gmem"],
        w2: ConstTensor[(1280, 5120, 1, 1), "f16", ((1280, 5120, 1, 1), (5120, 1, 1, 1)), "gmem"],
        b2: ConstTensor[(1280,), "f16", ((1280,), (1,)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])), op=T.ane.load())
            h = tf.empty(Tensor[(1, 5120, 1, 128), "f16", ((1, 5120, 1, 128), (655360, 128, 128, 1)), "smem"])
            y = tf.schedule((xs, w1[0:320, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[0:320]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 0, 0, 0))
            y = tf.schedule((xs, w1[320:640, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[320:640]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 320, 0, 0))
            y = tf.schedule((xs, w1[640:960, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[640:960]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 640, 0, 0))
            y = tf.schedule((xs, w1[960:1280, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[960:1280]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 960, 0, 0))
            y = tf.schedule((xs, w1[1280:1600, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[1280:1600]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 1280, 0, 0))
            y = tf.schedule((xs, w1[1600:1920, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[1600:1920]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 1600, 0, 0))
            y = tf.schedule((xs, w1[1920:2240, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[1920:2240]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 1920, 0, 0))
            y = tf.schedule((xs, w1[2240:2560, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[2240:2560]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 2240, 0, 0))
            y = tf.schedule((xs, w1[2560:2880, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[2560:2880]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 2560, 0, 0))
            y = tf.schedule((xs, w1[2880:3200, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[2880:3200]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 2880, 0, 0))
            y = tf.schedule((xs, w1[3200:3520, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[3200:3520]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 3200, 0, 0))
            y = tf.schedule((xs, w1[3520:3840, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[3520:3840]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 3520, 0, 0))
            y = tf.schedule((xs, w1[3840:4160, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[3840:4160]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 3840, 0, 0))
            y = tf.schedule((xs, w1[4160:4480, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[4160:4480]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 4160, 0, 0))
            y = tf.schedule((xs, w1[4480:4800, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[4480:4800]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 4480, 0, 0))
            y = tf.schedule((xs, w1[4800:5120, :, :, :], tf.empty(Tensor[(1, 320, 1, 128), "f16", ((1, 320, 1, 128), (40960, 128, 128, 1)), "smem"]), b1[4800:5120]), op=T.ane.conv(nonlinear=T.ane.Nonlinear.GELU))
            h = tf.insert_slice(h, y, (0, 4800, 0, 0))
            f = tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])
            y = tf.schedule((h, w2[0:64, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[0:64]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 0, 0, 0))
            y = tf.schedule((h, w2[64:128, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[64:128]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 64, 0, 0))
            y = tf.schedule((h, w2[128:192, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[128:192]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 128, 0, 0))
            y = tf.schedule((h, w2[192:256, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[192:256]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 192, 0, 0))
            y = tf.schedule((h, w2[256:320, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[256:320]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 256, 0, 0))
            y = tf.schedule((h, w2[320:384, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[320:384]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 320, 0, 0))
            y = tf.schedule((h, w2[384:448, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[384:448]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 384, 0, 0))
            y = tf.schedule((h, w2[448:512, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[448:512]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 448, 0, 0))
            y = tf.schedule((h, w2[512:576, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[512:576]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 512, 0, 0))
            y = tf.schedule((h, w2[576:640, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[576:640]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 576, 0, 0))
            y = tf.schedule((h, w2[640:704, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[640:704]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 640, 0, 0))
            y = tf.schedule((h, w2[704:768, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[704:768]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 704, 0, 0))
            y = tf.schedule((h, w2[768:832, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[768:832]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 768, 0, 0))
            y = tf.schedule((h, w2[832:896, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[832:896]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 832, 0, 0))
            y = tf.schedule((h, w2[896:960, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[896:960]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 896, 0, 0))
            y = tf.schedule((h, w2[960:1024, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[960:1024]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 960, 0, 0))
            y = tf.schedule((h, w2[1024:1088, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[1024:1088]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 1024, 0, 0))
            y = tf.schedule((h, w2[1088:1152, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[1088:1152]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 1088, 0, 0))
            y = tf.schedule((h, w2[1152:1216, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[1152:1216]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 1152, 0, 0))
            y = tf.schedule((h, w2[1216:1280, :, :, :], tf.empty(Tensor[(1, 64, 1, 128), "f16", ((1, 64, 1, 128), (8192, 128, 128, 1)), "smem"]), b2[1216:1280]), op=T.ane.conv())
            f = tf.insert_slice(f, y, (0, 1216, 0, 0))
            z = tf.schedule((f, xs, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "smem"])), op=T.ane.binary(kind=BinaryKind.ADD))
            return tf.schedule((z, tf.empty(Tensor[(1, 1280, 1, 128), "f16", ((1, 1280, 1, 128), (163840, 128, 128, 1)), "gmem"])), op=T.ane.store())
