# REQUIRES: sm89
# RUN: execute %s:CountDown %s:Identity
# RUN: execute %s:SwapTwice %s:Identity
# RUN: execute %s:StepAlongside %s:Identity
# RUN: execute %s:StepPastFloat %s:FirstFourRows
# RUN: execute %s:ResetPastFloat %s:FirstFourRows
# RUN: not tilefoundry schedule finalize %s:DoubleTwice %t.refused.py 2>&1 | filecheck %s
# RUN: tilefoundry schedule finalize %s:CountDown %t.first.py
# RUN: verify %t.first.py
# RUN: as_script %t.first.py:CountDown > %t.second.py
# RUN: as_script %t.second.py:CountDown > %t.third.py
# RUN: diff %t.second.py %t.third.py
# RUN: diff %t.first.py %t.second.py
# CHECK: cannot carry the f32 scalar 'scale'
# CHECK: at {{.*}}loop_scalars.py:[[# @LINE + 138]]

"""Scalars a loop carries, read as the row a copy takes from ``x``.

Round ``i`` of the outermost loop copies a row of ``x`` into row ``i`` of the
result, so the result equals ``x`` only when the carried scalars name row ``i``.
``StepPastFloat`` and ``ResetPastFloat`` read five rows and return the first four.
``DoubleTwice`` carries an ``f32`` scalar, which lowering refuses.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CountDown:
    """One scalar starts three rows ahead of ``i`` and steps back a row each round."""

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    row = i + 3
                    for _ in range(3):
                        row = row - 1
                    held = tf.schedule((x[row:row + 1, :], tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SwapTwice:
    """Two scalars trade places twice, so each ends where it started.

    Each next value reads both scalars as the round leaves them. A swap that
    writes one before the other reads it leaves both on the same row.
    """

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    a = i
                    b = 3 - i
                    for _ in range(2):
                        t = a
                        a = b
                        b = t
                    left = tf.schedule((x[a:a + 1, 0:4], tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                    right = tf.schedule((x[3 - b:4 - b, 4:8], tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, left, (i, 0))
                    acc = tf.insert_slice(acc, right, (i, 4))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class StepAlongside:
    """One loop carries the result tile and the row it copies next, a row on each round."""

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                row = 0
                for i in range(4):
                    held = tf.schedule((x[row:row + 1, :], tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                    row = row + 1
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class StepPastFloat:
    """A row number starts at 16777219, which a float cannot hold, and steps a row each round.

    The row taken is the number less 16777219, so a start rounded to 16777220
    takes each row one late.
    """

    @func
    def rows(x: Tensor[(5, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                row = 16777219
                for i in range(4):
                    held = tf.schedule(
                        (x[row - 16777219:row - 16777218, :], tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])),
                        op=T.copy(),
                    )
                    acc = tf.insert_slice(acc, held, (i, 0))
                    row = row + 1
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class ResetPastFloat:
    """A number starts at 16777219 and is set back to it at the end of each round.

    Round ``i`` takes the row the number less 16777219 plus ``i`` names, so a
    start or a reset rounded to 16777220 takes a row one late.
    """

    @func
    def rows(x: Tensor[(5, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                base = 16777219
                for i in range(4):
                    held = tf.schedule(
                        (x[base - 16777219 + i:base - 16777218 + i, :], tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])),
                        op=T.copy(),
                    )
                    acc = tf.insert_slice(acc, held, (i, 0))
                    base = 16777219
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class DoubleTwice:
    """An ``f32`` scale starts at one and doubles each round."""

    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                held = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32", (4, 8), "rmem"])), op=T.copy())
                scale = 1.0
                for _ in range(2):
                    scale = scale * 2.0
                return tf.schedule((held * scale, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())



@module(entry="run", target=cpu.Target())
class Identity:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x


@module(entry="run", target=cpu.Target())
class FirstFourRows:
    @func
    def run(x: Tensor[(5, 8), "f32"]):
        return x[:4, :]
