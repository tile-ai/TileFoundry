# REQUIRES: sm89
# RUN: roundtrip %s:MiddleBlock
# RUN: execute %s:MiddleBlock %s:Reference

"""Slice a register tensor along two axes that each lane holds in full."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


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


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class Reference:
    @func
    def run(a: Tensor[(4, 4, 32), "f32"]):
        return a[1:3, 1:3, :]
