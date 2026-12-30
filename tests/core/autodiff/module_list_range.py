# RUN: roundtrip %s:Stack
# RUN: not tilefoundry autodiff %s:Stack --wrt x --recompute Stack.layers.1:h 2>&1 | filecheck %s --check-prefix=REFUSED30

# REFUSED30: {{^}}tilefoundry: error: {{.*}}loop over 'layers' must be range(a, b) with step 1
"""A loop over every second element of a ModuleList that also runs past its end."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward")
class Layer:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        h = tf.matmul(x, w)
        return h * tf.exp(-h)


@module(entry="forward", target=cpu.Target())
class Stack:
    layers = ModuleList(Layer, 3)

    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        h = x
        for t in range(0, 4, 2):
            h = layers[t](h, w)
        return h
