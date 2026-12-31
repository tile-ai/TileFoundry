# RUN: evaluate %s:Where %s:Plain
# RUN: evaluate %s:Typed %s:Plain
# RUN: evaluate %s:WhereInWith %s:Plain
# RUN: evaluate %s:Nested %s:PlainNested

"""A loop carries a name that only annotated assignments update."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="f", target=cpu.Target())
class Plain:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h = tf.add(h, h)
        return h


@module(entry="f", target=cpu.Target())
class Where:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h: where(storage="gmem") = tf.add(h, h)
        return h


@module(entry="f", target=cpu.Target())
class Typed:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h: Tensor[(4,), "f32"] = tf.add(h, h)
        return h


@module(entry="f", target=cpu.Target(), topologies=(Topology("cta", 4),))
class WhereInWith:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            with Mesh(("cta",), layout=(4,), names=("c",)):
                h: where(storage="gmem") = tf.add(h, h)
        return h


@module(entry="f", target=cpu.Target())
class PlainNested:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            for u in range(2):
                h = tf.add(h, h)
        return h


@module(entry="f", target=cpu.Target())
class Nested:
    @func
    def f(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            for u in range(2):
                h: where(storage="gmem") = tf.add(h, h)
        return h
