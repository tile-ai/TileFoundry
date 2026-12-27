# RUN: roundtrip %s:Online | filecheck %s --strict-whitespace --match-full-lines

# CHECK:            m_new = tf.max(m, x)
# CHECK:            corr = tf.sub(m, m_new)
# CHECK:            o = o_2
# CHECK-NEXT:            m = m_new
# CHECK-NEXT:        return (m, o)

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="online", target=cpu.Target())
class Online:
    @func
    def online(x: Tensor[(4,), "f32"]):
        m = tf.zeros(Tensor[(4,), "f32"])
        o = tf.zeros(Tensor[(4,), "f32"])
        for i in range(4):
            m_new = tf.maximum(m, x)
            corr = tf.sub(m, m_new)
            o = tf.add(o, corr)
            m = m_new
        return (m, o)
