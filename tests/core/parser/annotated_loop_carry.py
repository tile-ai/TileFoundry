# RUN: evaluate %s:AnnotatedCarry.where_only %s:AnnotatedCarry.plain
# RUN: evaluate %s:AnnotatedCarry.typed %s:AnnotatedCarry.plain
# RUN: evaluate %s:AnnotatedCarry.where_in_with %s:AnnotatedCarry.plain
# RUN: evaluate %s:AnnotatedCarry.nested %s:AnnotatedCarry.plain_nested
# RUN: evaluate %s:AnnotatedCarry.write_only %s:AnnotatedCarry.double

"""A loop carries a name that only annotated assignments update."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="plain", target=cpu.Target(), topologies=(Topology("cta", 4),))
class AnnotatedCarry:
    @func
    def plain(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h = tf.add(h, h)
        return h

    @func
    def where_only(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h: where(storage="gmem") = tf.add(h, h)
        return h

    @func
    def typed(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            h: Tensor[(4,), "f32"] = tf.add(h, h)
        return h

    @func
    def where_in_with(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            with Mesh(("cta",), layout=(4,), names=("c",)):
                h: where(storage="gmem") = tf.add(h, h)
        return h

    @func
    def plain_nested(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            for u in range(2):
                h = tf.add(h, h)
        return h

    @func
    def nested(x: Tensor[(4,), "f32"]):
        h = x
        for t in range(2):
            for u in range(2):
                h: where(storage="gmem") = tf.add(h, h)
        return h

    @func
    def double(x: Tensor[(4,), "f32"]):
        return tf.add(x, x)

    @func
    def write_only(x: Tensor[(4,), "f32"]):
        """The inner loop writes `h` and never reads it, two regions below its first value."""
        h = x
        for t in range(2):
            with Mesh(("cta",), layout=(4,), names=("c",)):
                for u in range(2):
                    h = tf.add(x, x)
        return h
