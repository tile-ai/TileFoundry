"""A thread-placed value consumed after escaping into a CTA-only scope."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(
    entry="run",
    target=cpu.Target(),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class ValueEscapes:
    @func
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (4,), names=("lane",)) as lanes:
            value = tf.reshard(x, (8 @ lanes.lane,), "rmem")
        with Mesh(("cta",), (2,), names=("block",)) as _blocks:
            return tf.add(value, value)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: input 0 is laid out more finely than the scope it runs in; write it inside that scope, or reshard it back first
# CHECK: at {{.*}}/value_escapes.py:[[# @LINE - 4]]:20
