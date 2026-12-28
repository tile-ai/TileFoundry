# RUN: tilefoundry autodiff %s:Elementwise --wrt x | filecheck %s --check-prefix=PRINTPAIR

# PRINTPAIR-DAG: class ElementwiseForward:
# PRINTPAIR-DAG: class ElementwiseBackward:
# RUN: not tilefoundry autodiff %s:ElementwiseBackward --wrt dy 2>&1 | filecheck %s --check-prefix=SECOND

# SECOND: {{^}}tilefoundry: error: {{.*}}second derivative is not supported

# RUN: gradients %s:Elementwise --wrt x,w,b
# RUN: tilefoundry autodiff %s:Elementwise %t.case11.py --wrt x,w,b
# RUN: roundtrip %t.case11.py:ElementwiseForward
# RUN: roundtrip %t.case11.py:ElementwiseBackward
# RUN: as_script %t.case11.py:ElementwiseForward %t.case11.py:ElementwiseBackward > %t.printed
# RUN: diff %t.case11.py %t.printed
# RUN: not tilefoundry autodiff %s:Elementwise --wrt '' 2>&1 | filecheck %s --check-prefix=REFUSED0
# RUN: not tilefoundry autodiff %s:Elementwise --wrt q 2>&1 | filecheck %s --check-prefix=REFUSED1

# REFUSED0: {{^}}tilefoundry: error: {{.*}}wrt names no parameter

# REFUSED1: {{^}}tilefoundry: error: {{.*}}wrt 'q' is not a parameter
"""Pointwise ops with broadcast inputs: each Binary and Unary kind that has a rule."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Elementwise:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3,), "f32"], b: Tensor[(4, 1), "f32"]):
        h = x * w + b
        e = tf.exp(-h) / (h * h + 1.0)
        m = tf.maximum(e, h - x)
        return tf.rsqrt(tf.square(m) + 1.0) - m


ElementwiseForward, ElementwiseBackward = differentiate(Elementwise, wrt=("x",))
