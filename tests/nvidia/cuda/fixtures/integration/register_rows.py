"""Slices of a register tensor along axes no Split covers.

Each lane holds one index of the last axis, in registers numbered along the axes before it.
Lowering cuts each slice as a window one element long on those axes and views it at the
slice's shape. ``MiddleRows`` takes indices 1 and 2 of the first axis, a run of registers.
``MiddleBlock`` takes indices 1 and 2 of each of the first two axes, which is no run.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rows",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class MiddleRows:
    @func
    def rows(a: Tensor[(4, 32), "f32"]) -> Tensor[(2, 32), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                held = tf.schedule(
                    (a, tf.empty(Tensor[(4, 32), "f32", ((4, 32 @ threads.lane), (32, 1)), "rmem"])),
                    op=T.copy(),
                )
                output = tf.zeros(Tensor[(2, 32), "f32"])
                return tf.insert_slice(output, held[1:3, :], (0, 0))


@module(
    entry="block",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class MiddleBlock:
    @func
    def block(a: Tensor[(4, 4, 32), "f32"]) -> Tensor[(2, 2, 32), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                held = tf.schedule(
                    (
                        a,
                        tf.empty(
                            Tensor[(4, 4, 32), "f32", ((4, 4, 32 @ threads.lane), (128, 32, 1)), "rmem"]
                        ),
                    ),
                    op=T.copy(),
                )
                output = tf.zeros(Tensor[(2, 2, 32), "f32"])
                return tf.insert_slice(output, held[1:3, 1:3, :], (0, 0, 0))
