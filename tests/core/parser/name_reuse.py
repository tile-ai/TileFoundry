# RUN: roundtrip %s:NameReuse
# RUN: evaluate %s:NameReuse.read_before_inner_loop %s:NameReuse.unrolled

"""Two live values never share a printed name, and the parser reads each name in program order."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="read_before_inner_loop", target=cpu.Target(), topologies=(Topology("cta", 4),))
class NameReuse:
    @func
    def read_before_inner_loop(x: Tensor[(4,), "f32"]):
        h = x
        s = x
        for t in range(2):
            s = tf.add(s, h)
            for u in range(2):
                h = tf.add(h, x)
        return tf.sub(s, h)

    @func
    def unrolled(x: Tensor[(4,), "f32"]):
        s = tf.add(x, x)
        h = tf.add(tf.add(x, x), x)
        s = tf.add(s, h)
        h = tf.add(tf.add(h, x), x)
        return tf.sub(s, h)

    @func
    def two_loops(x: Tensor[(4,), "f32"], y: Tensor[(4,), "f32"]):
        h = tf.add(x, x)
        for t in range(2):
            h = tf.add(h, x)
        first = h
        h = tf.add(y, y)
        for t in range(2):
            h = tf.add(h, y)
        return tf.sub(first, h)

    @func
    def swap_entering_loop(x: Tensor[(4,), "f32"], y: Tensor[(4,), "f32"]):
        a = x
        b = y
        for t in range(2):
            a, b = b, a
            for u in range(2):
                a = tf.add(a, x)
                b = tf.mul(b, y)
        return tf.sub(a, b)

    @func
    def tuple_carry(x: Tensor[(4,), "f32"], y: Tensor[(4,), "f32"]):
        p = (x, y)
        for t in range(3):
            p = (tf.add(p[1], y), p[0])
        return tf.sub(p[0], p[1])

    @func
    def with_results(x: Tensor[(4,), "f32"], y: Tensor[(4,), "f32"]):
        with Mesh(("cta",), layout=(4,), names=("c",)):
            count = 2
            same = y
            unread = tf.mul(x, y)
            h = tf.add(x, y)
        for t in range(count):
            with Mesh(("cta",), layout=(4,), names=("c",)):
                unread = tf.mul(h, same)
                h = tf.add(h, unread)
        return h
