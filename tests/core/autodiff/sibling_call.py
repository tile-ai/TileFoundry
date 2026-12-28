# RUN: gradients %s:SiblingCall --wrt x,w1,w2
# RUN: tilefoundry autodiff %s:SiblingCall %t.case56.py --wrt x,w1,w2
# RUN: roundtrip %t.case56.py:SiblingCallForward
# RUN: roundtrip %t.case56.py:SiblingCallBackward
# RUN: as_script %t.case56.py:SiblingCallForward %t.case56.py:SiblingCallBackward > %t.printed
# RUN: diff %t.case56.py %t.printed
# RUN: not tilefoundry autodiff %s --wrt x --recompute SiblingCall.forward:a 2>&1 | filecheck %s --check-prefix=REFUSED18

# REFUSED18: {{^}}tilefoundry: error: {{.*}}result of calling 'layer'
"""A function that calls another function of its Module twice; the callee returns a tuple."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class SiblingCall:
    @func
    def layer(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        h = tf.matmul(x, w)
        return h * h, h

    @func
    def forward(x: Tensor[(4, 3), "f32"], w1: Tensor[(3, 3), "f32"], w2: Tensor[(3, 3), "f32"]):
        a, ha = layer(x, w1)
        b, hb = layer(a, w2)
        return b + ha
