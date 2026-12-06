"""Rows staged through a three-slot ring, with and without the conditions for running ahead.

``RowsAhead`` meets every condition, as do ``WrittenAfterCopy``, which writes row ``i`` over the
copied row ``3 - i`` before reading it, ``SharedSeed``, whose lanes first read a row placed on the
ring's first slot, ``TwoWarps`` on two warps and ``HalfOfFourWarps`` on warps 0 and 1 of four.
``ReadInSlice`` reads the ring off the warp's common path, ``SourceInLoop`` takes the row outside
the copy's region, ``CopyInInnerLoop`` copies from a loop in its region, ``TwoCopiesOneRing``
copies rows ``i`` and ``i + 4`` into one ring, ``WrittenBeforeCopy`` writes the ring before its
copy, and ``WrittenSource`` copies a tensor the program wrote. These six keep each copy in place.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class RowsAhead:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class ReadInSlice:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    with threads[0:1] as _reader:
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                with threads[0:1] as _out:
                    return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SourceInLoop:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    source = x[i:i + 1, :]
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((source, ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyInInnerLoop:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        for _ in range(2):
                            ring = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((ring, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class TwoCopiesOneRing:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                    with threads[0:1] as _lower:
                        lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy_async())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenBeforeCopy:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SharedSeed:
    @func
    def rows(x: Tensor[(5, 8), "f32"]) -> Tensor[(5, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:1] as _seeder:
                    seed = tf.schedule((x[4:5, :], tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"])), op=T.copy())
                kept = tf.schedule((seed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                acc = tf.insert_slice(tf.zeros(Tensor[(5, 8), "f32", "rmem"]), kept, (4, 0))
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(5, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenAfterCopy:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[3 - i:4 - i, :], ring), op=T.copy_async())
                    fixed = tf.schedule((x[i:i + 1, :], row), op=T.copy())
                    held = tf.schedule((fixed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 64)))
class TwoWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(64,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 128)))
class HalfOfFourWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
                with threads[0:64] as _half:
                    acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                    for i in range(4):
                        ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                        with Mesh(("thread",), layout=(64,), names=("thread",)) as flat:
                            with flat[0:1] as _writer:
                                row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                        acc = tf.insert_slice(acc, held, (i, 0))
                    out = tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                return out


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class WrittenSource:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                source = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((source[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
