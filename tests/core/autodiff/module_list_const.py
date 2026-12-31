# RUN: roundtrip %s:Stack
# RUN: not tilefoundry autodiff %s:Stack --wrt x --recompute Stack.layers.1:h 2>&1 | filecheck %s --check-prefix=REFUSED31

# REFUSED31: {{^}}tilefoundry: error: {{.*}}'Layer' holds a ConstTensor
"""Each element of a ModuleList holds a ConstTensor weight."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward")
class Layer:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: ConstTensor[(3, 3), "f32"]):
        h = tf.matmul(x, w)
        return h * tf.exp(-h)


@module(entry="forward", target=cpu.Target())
class Stack:
    layers = ModuleList(Layer, 3)

    @func
    def forward(x: Tensor[(4, 3), "f32"]):
        h = x
        for t in range(3):
            h = layers[t](h)
        return h
