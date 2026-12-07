"""A shared tile that varies over CTAs 0 and 1, zeroed by its first thread and stored by TMA.

``FillInReach`` declares ``first`` as the slice ``ctas[:2]``, so CTAs 0 and 1 reach the
fill and each zeroes its own copy. ``FillOutsideReach`` declares ``first`` on CTAs 0 and 1
inside ``ctas[1:4]``: only CTA 1 reaches it, and CTA 0's copy is never zeroed. The
``ManyCtas`` pair does the same over ``CTAS`` CTAs, more than can be listed one by one.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64
CTAS = (1 << 20) + 2
TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 4), Topology("thread", 32))
MANY = (Topology("cta", CTAS), Topology("thread", 32))


@module(entry="store", target=TARGET, topologies=TOPOLOGIES)
class FillInReach:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(4,), names=("block",)) as ctas:
            with ctas[:2] as first:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                    out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                    for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                        staged = tf.zeros(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                        tile = tf.schedule(
                            (staged, tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])), op=T.copy_async_tensor()
                        )
                        out = tf.insert_slice(out, tile, (row, 0))
                    return out


@module(entry="store", target=TARGET, topologies=TOPOLOGIES)
class FillOutsideReach:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(4,), names=("block",)) as ctas:
            with ctas[1:4] as _late:
                with Mesh(ctas[0:2], layout=(2,), names=("block",)) as first:
                    with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                        out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                        for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                            staged = tf.zeros(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                            tile = tf.schedule(
                                (staged, tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])), op=T.copy_async_tensor()
                            )
                            out = tf.insert_slice(out, tile, (row, 0))
                        return out


@module(entry="store", target=TARGET, topologies=MANY)
class FillInManyCtas:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as ctas:
            with ctas[:CTAS - 1] as first:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                    out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                    for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                        staged = tf.zeros(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                        tile = tf.schedule(
                            (staged, tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])), op=T.copy_async_tensor()
                        )
                        out = tf.insert_slice(out, tile, (row, 0))
                    return out


@module(entry="store", target=TARGET, topologies=MANY)
class FillOutsideManyCtas:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as ctas:
            with ctas[1:CTAS] as _late:
                with Mesh(ctas[0:CTAS - 1], layout=(CTAS - 1,), names=("block",)) as first:
                    with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                        out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                        for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                            staged = tf.zeros(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                            tile = tf.schedule(
                                (staged, tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])), op=T.copy_async_tensor()
                            )
                            out = tf.insert_slice(out, tile, (row, 0))
                        return out
