"""Authored prim_func conditions using dimension arithmetic and scalar bools."""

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


@module(entry="nested", target=cpu.Target(), topologies=(Topology("thread", 32),))
class NestedComparisonInWhile:
    @prim_func(target=cpu.Target())
    def nested(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                while (i > 0) != (i + 1 >= 4):
                    T.abort(message="stop")


@module(entry="nested", target=cpu.Target(), topologies=(Topology("thread", 32),))
class PlainNestedComparison:
    @prim_func(target=cpu.Target())
    def nested(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                for j in range(4):
                    if (i < 3) == (j < 2):
                        T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ElementOfComparison:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            if (a < 1.0)[0]:
                T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ElementOfNestedComparison:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            if ((a < 1.0) == (a < 2.0))[0]:
                T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class LiteralArithmetic:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for n in range(8):
                if 2 * 3 < n:
                    T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class Conjunction:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if i % 2 == 1 and i < 3:
                    T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class ConjunctionInComparison:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if (i < 3 and i > 0) == (i < 2):
                    T.abort(message="stop")


@module(entry="run", target=cpu.Target(), topologies=(Topology("thread", 32),))
class NestedConjunction:
    @prim_func(target=cpu.Target())
    def run(a: Tensor[(1,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            for i in range(4):
                if (i > 0 and i < 3) and i % 2 == 1:
                    T.abort(message="stop")

# RUN: roundtrip %s:ArithmeticInNestedComparison
# RUN: roundtrip %s:NestedComparisonInWhile
# RUN: roundtrip %s:PlainNestedComparison
# RUN: roundtrip %s:ElementOfComparison
# RUN: roundtrip %s:ElementOfNestedComparison
# RUN: roundtrip %s:Conjunction
# RUN: roundtrip %s:ConjunctionInComparison
# RUN: roundtrip %s:NestedConjunction
# RUN: roundtrip %s:LiteralArithmetic
# RUN: not as_script %s:ArithmeticBesideNestedComparison 2>&1 | filecheck %s --check-prefix=CHECK-BESIDE
# CHECK-BESIDE: Binary EQ: dtype mismatch
# RUN: not as_script %s:ArithmeticAlone 2>&1 | filecheck %s --check-prefix=CHECK-ALONE
# CHECK-ALONE: condition must be rank-0 bool
