"""One thread copies x out, named on 128 threads declared anew where fewer of them reach.

``CopyInReach`` declares the 128 threads inside ``threads[0:64]`` and copies on its
``[0:32]``, threads that reach there. ``CopyOutsideReach`` copies on its ``[64:96]``, which
no thread that reaches executes. ``CalleeOutsideCaller`` copies on thread 64 in a function
that ``threads[0:32]`` calls, which declares the 128 threads anew itself. ``StagedOutsideReach``
stages the rows of x through a ring that a loop in ``threads[0:64]`` issues ahead, each on
thread 64 of the 128 threads declared anew.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))
ADA = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyInReach:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:64] as _first:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[0:32] as _copier:
                        return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyOutsideReach:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:64] as _first:
                with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                    with flat[64:96] as _copier:
                        return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CalleeOutsideCaller:
    @func
    def put(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
            with flat[64:65] as _writer:
                return tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:32] as _first:
                return put(x)


@module(entry="rows", target=ADA, topologies=TOPOLOGIES)
class StagedOutsideReach:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
            with threads[0:64] as _half:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                        with flat[64:65] as _writer:
                            row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                out = tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
            return out
