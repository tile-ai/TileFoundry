# RUN: roundtrip %s:Gather | filecheck %s

# CHECK-NOT: for i in tf.tile(
# CHECK: for i in range(8):
# CHECK-NOT: for i in tf.tile(

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="gather", target=cpu.Target())
class Gather:
    @func
    def gather(x: Tensor[(8,), "f32"]):
        out = tf.zeros(Tensor[(), "f32"])
        for i in range(8):
            out = tf.add(out, x[i])
        return out
