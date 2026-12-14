"""prim_func conditions whose integer arithmetic is not a side of their only comparison."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="nested", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ArithmeticInNestedComparison:
    @prim_func(target=cpu.Target())
    def nested(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if (i % 2 == 1) == (i < 3):
                    T.abort(message="stop")


@module(entry="beside", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ArithmeticBesideNestedComparison:
    @prim_func(target=cpu.Target())
    def beside(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if (i < 3) == i % 2:
                    T.abort(message="stop")


@module(entry="alone", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ArithmeticAlone:
    @prim_func(target=cpu.Target())
    def alone(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if i % 2:
                    T.abort(message="stop")
