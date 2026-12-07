"""x staged through shared memory between two threads, in regions that name other threads.

``InSlice`` writes on thread 16 and reads on thread 17 of 128 threads declared anew inside
``threads[0:32]``: only those 32 reach the barrier. ``InCallee`` does so in a function that
``threads[0:32]`` calls, ``WarpPartlyReached`` in a plain 32-thread mesh in ``threads[0:48]``.
``LanesCross`` writes on thread 16 and reads on thread 48, both named on 128 threads declared
anew inside a plain 32-thread mesh, which every thread runs. ``TwoWriters`` writes ``top`` on
thread 16 and ``low`` on thread 80 inside a plain 64-thread mesh and reads both on thread 48.
``OneNamed`` writes on thread 16 and reads on thread 48 inside a plain one-thread mesh.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class InSlice:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:32] as _first:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[16:17] as _writer:
                        staged = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                    with flat[17:18] as _reader:
                        return tf.schedule((staged, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class InCallee:
    @func
    def stage(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
            with flat[16:17] as _writer:
                staged = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
            with flat[17:18] as _reader:
                return tf.schedule((staged, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:32] as _first:
                return stage(x)


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class LanesCross:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as _threads:
            with Mesh(("thread",), layout=(32,), names=("warp",)) as _lanes:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[16:17] as _writer:
                        staged = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                with Mesh(("thread",), layout=(128,), names=("thread",)) as again:
                    with again[48:49] as _reader:
                        return tf.schedule((staged, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class TwoWriters:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as _threads:
            with Mesh(("thread",), layout=(64,), names=("half",)) as _half:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[16:17] as _first:
                        top = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                    with flat[80:81] as _second:
                        low = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                with Mesh(("thread",), layout=(128,), names=("thread",)) as again:
                    with again[48:49] as _reader:
                        out = tf.schedule((top, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                        bottom = tf.schedule((low[2:4, :], tf.empty(Tensor[(2, 8), "f32"])), op=T.copy())
                        return tf.insert_slice(out, bottom, (2, 0))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class OneNamed:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as _threads:
            with Mesh(("thread",), layout=(1,), names=("one",)) as _one:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[16:17] as _writer:
                        staged = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                with Mesh(("thread",), layout=(128,), names=("thread",)) as again:
                    with again[48:49] as _reader:
                        return tf.schedule((staged, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class WarpPartlyReached:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:48] as _reached:
                with Mesh(("thread",), layout=(32,), names=("warp",)) as _lanes:
                    with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                        with flat[16:17] as _writer:
                            staged = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "smem"])), op=T.copy())
                        with flat[17:18] as _reader:
                            return tf.schedule((staged, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
