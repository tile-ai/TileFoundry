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

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Binary: Binary EQ: dtype mismatch (bool vs i64); operands are never promoted, and a Python literal is f32 or i64 like any other. Write the dtype you want: tf.cast(<operand>, dtype='bool'). See `tilefoundry spec dsl binary`
# CHECK: at {{.*}}/parser_condition_arithmetic.py:[[# @LINE - 76]]:20
