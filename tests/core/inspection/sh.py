# RUN: roundtrip %s:Sh | filecheck %s

# CHECK-DAG: topk = tf.topk(

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="sh", target=cpu.Target())
class Sh:
    @func
    def sh(x: Tensor[(4, 8), "f32"]):
        vals, idx = tf.topk(x, k=3, axis=-1, largest=True, sorted=True)
        return vals
