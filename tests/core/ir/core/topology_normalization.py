# RUN: roundtrip %s | filecheck %s
# CHECK: topologies=(Topology("thread", 128),)

from __future__ import annotations

from tilefoundry import services
from tilefoundry.dsl import *
from tilefoundry.target import cpu

_THREAD = Topology("thread", services.simplify_dim("mul", (32, 4)))


@module(entry="run", target=cpu.Target(), topologies=(_THREAD,))
class StaticTopology:
    @func
    def run(x: Tensor[(1,), "f32"]):
        return x
