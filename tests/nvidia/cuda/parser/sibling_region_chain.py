"""An accumulator carried across sibling thread regions of one mesh."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 256)),
)
class SiblingRegionChain:
    @func
    def run(
        a: Tensor[(64, 32), "bf16"],
        c: Tensor[(64, 32), "bf16"],
    ) -> Tensor[(64, 32), "bf16"]:
        with Mesh(("cta",), (1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",),
                (2, 128),
                names=("role", "participant"),
            ) as threads:
                with threads[1, :] as _compute:
                    acc = tf.zeros(Tensor[(64, 32), "bf16"])
                with threads[0, :32] as _loader:
                    lhs = tf.cast(a, dtype="bf16")
                with threads[1, :] as _compute:
                    acc = acc + lhs
                with threads[0, :32] as _loader:
                    rhs = tf.cast(c, dtype="bf16")
                with threads[1, :] as _compute:
                    acc = acc + rhs
                return acc

# RUN: roundtrip %s:SiblingRegionChain | filecheck %s
# CHECK: @module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 256),))
# CHECK: class SiblingRegionChain:
# CHECK: @func
# CHECK: def run(
# CHECK: a: Tensor[(64, 32), "bf16"],
# CHECK: c: Tensor[(64, 32), "bf16"]
# CHECK: ) -> Tensor[(64, 32), "bf16"]:
# CHECK: with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# CHECK: with Mesh(("thread",), layout=(2, 128), names=("role", "participant")) as thread:
# CHECK: with thread[1:] as thread_2:
# CHECK: acc = tf.zeros(type=Tensor[(64, 32), "bf16"])
# CHECK: with thread[:1, :32] as thread_3:
# CHECK: lhs = tf.cast(a, dtype="bf16")
# CHECK: with thread[1:] as thread_4:
# CHECK: acc_3 = tf.add(acc, lhs)
# CHECK: with thread[:1, :32] as thread_5:
# CHECK: rhs = tf.cast(c, dtype="bf16")
# CHECK: with thread[1:] as thread_6:
# CHECK: acc_5 = tf.add(acc_3, rhs)
# CHECK: return acc_5
