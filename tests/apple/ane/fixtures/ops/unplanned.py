"""Scheduled transfers that lowering or code generation refuses; each breaks one transfer rule."""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class StoreLoaded:
    """A store whose source is a load, with no computation between them."""

    @func
    def main(x: Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.load())
            return tf.schedule((xs, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"])), op=T.ane.store())


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class StoreRead:
    """A stored result that a later task reads again."""

    @func
    def main(x: Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.load())
            ys = tf.schedule((xs, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.unary(abs=True))
            zs = tf.schedule((ys, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.unary(bias=1.0))
            out = tf.empty(Tensor[(1, 8, 6, 16), "f16", ((1, 8, 6, 16), (1536, 192, 32, 1)), "gmem"])
            out = tf.insert_slice(out, tf.schedule((ys, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (1536, 192, 32, 1)), "gmem"])), op=T.ane.store()), (0, 0, 0, 0))
            return tf.insert_slice(out, tf.schedule((zs, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (1536, 192, 32, 1)), "gmem"])), op=T.ane.store()), (0, 4, 0, 0))


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Unstored:
    """An output that the entry returns from L2 instead of storing it."""

    @func
    def main(x: Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.load())
            return tf.schedule((xs, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.unary(abs=True))


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class StoredTwice:
    """One L2 result stored into two windows of the output."""

    @func
    def main(x: Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.load())
            ys = tf.schedule((xs, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (384, 96, 16, 1)), "smem"])), op=T.ane.unary(abs=True))
            out = tf.empty(Tensor[(1, 8, 6, 16), "f16", ((1, 8, 6, 16), (1536, 192, 32, 1)), "gmem"])
            out = tf.insert_slice(out, tf.schedule((ys, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (1536, 192, 32, 1)), "gmem"])), op=T.ane.store()), (0, 0, 0, 0))
            return tf.insert_slice(out, tf.schedule((ys, tf.empty(Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (1536, 192, 32, 1)), "gmem"])), op=T.ane.store()), (0, 4, 0, 0))


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Copied:
    """An input inserted into a window of the output, which needs a copy."""

    @func
    def main(x: Tensor[(1, 4, 6, 16), "f16", ((1, 4, 6, 16), (768, 192, 32, 1)), "gmem"]):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            out = tf.empty(Tensor[(1, 8, 6, 16), "f16", ((1, 8, 6, 16), (1536, 192, 32, 1)), "gmem"])
            return tf.insert_slice(out, x, (0, 4, 0, 0))


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class LaneOverflow:
    """A convolution whose coefficient lanes hold 72 KiB each; Apple splits above 64 KiB."""

    @func
    def main(
        x: Tensor[(1, 64, 16, 16), "f16", ((1, 64, 16, 16), (32768, 512, 32, 1)), "gmem"],
        w: ConstTensor[(1024, 64, 3, 3), "f16", ((1024, 64, 3, 3), (576, 9, 3, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 64, 16, 16), "f16", ((1, 64, 16, 16), (16384, 256, 16, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule((xs, w, tf.empty(Tensor[(1, 1024, 16, 16), "f16", ((1, 1024, 16, 16), (262144, 256, 16, 1)), "smem"])), op=T.ane.conv(padding=(1, 1)))
            return tf.schedule((y, tf.empty(Tensor[(1, 1024, 16, 16), "f16", ((1, 1024, 16, 16), (524288, 512, 32, 1)), "gmem"])), op=T.ane.store())


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class WindowUnwritten:
    """A map read from L2 after a convolution wrote one of its two channel windows."""

    @func
    def main(
        x: Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "gmem"],
        w: ConstTensor[(32, 32, 1, 1), "f16", ((32, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.load())
            h = tf.empty(Tensor[(1, 64, 1, 64), "f16", ((1, 64, 1, 64), (4096, 64, 64, 1)), "smem"])
            y = tf.schedule((xs, w, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.conv())
            h = tf.insert_slice(h, y, (0, 32, 0, 0))
            z = tf.schedule((h, tf.empty(Tensor[(1, 64, 1, 64), "f16", ((1, 64, 1, 64), (4096, 64, 64, 1)), "smem"])), op=T.ane.unary(abs=True))
            return tf.schedule((z, tf.empty(Tensor[(1, 64, 1, 64), "f16", ((1, 64, 1, 64), (4096, 64, 64, 1)), "gmem"])), op=T.ane.store())


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class WindowStored:
    """A map written in two channel windows by convolutions, then stored from L2."""

    @func
    def main(
        x: Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "gmem"],
        w: ConstTensor[(64, 32, 1, 1), "f16", ((64, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.load())
            h = tf.empty(Tensor[(1, 64, 1, 64), "f16", ((1, 64, 1, 64), (4096, 64, 64, 1)), "smem"])
            y = tf.schedule((xs, w[0:32, :, :, :], tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.conv())
            h = tf.insert_slice(h, y, (0, 0, 0, 0))
            y = tf.schedule((xs, w[32:64, :, :, :], tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.conv())
            h = tf.insert_slice(h, y, (0, 32, 0, 0))
            return tf.schedule((h, tf.empty(Tensor[(1, 64, 1, 64), "f16", ((1, 64, 1, 64), (4096, 64, 64, 1)), "gmem"])), op=T.ane.store())


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class WindowOfRows:
    """A convolution that writes a channel window of a map of two rows."""

    @func
    def main(
        x: Tensor[(1, 32, 2, 64), "f16", ((1, 32, 2, 64), (4096, 128, 64, 1)), "gmem"],
        w: ConstTensor[(64, 32, 1, 1), "f16", ((64, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 2, 64), "f16", ((1, 32, 2, 64), (4096, 128, 64, 1)), "smem"])), op=T.ane.load())
            h = tf.empty(Tensor[(1, 64, 2, 64), "f16", ((1, 64, 2, 64), (8192, 128, 64, 1)), "smem"])
            y = tf.schedule((xs, w[0:32, :, :, :], tf.empty(Tensor[(1, 32, 2, 64), "f16", ((1, 32, 2, 64), (4096, 128, 64, 1)), "smem"])), op=T.ane.conv())
            h = tf.insert_slice(h, y, (0, 0, 0, 0))
            y = tf.schedule((xs, w[32:64, :, :, :], tf.empty(Tensor[(1, 32, 2, 64), "f16", ((1, 32, 2, 64), (4096, 128, 64, 1)), "smem"])), op=T.ane.conv())
            h = tf.insert_slice(h, y, (0, 32, 0, 0))
            z = tf.schedule((h, tf.empty(Tensor[(1, 64, 2, 64), "f16", ((1, 64, 2, 64), (8192, 128, 64, 1)), "smem"])), op=T.ane.unary(abs=True))
            return tf.schedule((z, tf.empty(Tensor[(1, 64, 2, 64), "f16", ((1, 64, 2, 64), (8192, 128, 64, 1)), "gmem"])), op=T.ane.store())


@module(entry="main", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class PassesUnbiased:
    """A convolution to 320 outputs without a bias: each lane holds passes of 16 and 4 outputs."""

    @func
    def main(
        x: Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "gmem"],
        w: ConstTensor[(320, 32, 1, 1), "f16", ((320, 32, 1, 1), (32, 1, 1, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            xs = tf.schedule((x, tf.empty(Tensor[(1, 32, 1, 64), "f16", ((1, 32, 1, 64), (2048, 64, 64, 1)), "smem"])), op=T.ane.load())
            y = tf.schedule((xs, w, tf.empty(Tensor[(1, 320, 1, 64), "f16", ((1, 320, 1, 64), (20480, 64, 64, 1)), "smem"])), op=T.ane.conv())
            return tf.schedule((y, tf.empty(Tensor[(1, 320, 1, 64), "f16", ((1, 320, 1, 64), (20480, 64, 64, 1)), "gmem"])), op=T.ane.store())
