# RUN: roundtrip %s:Stack
# RUN: not tilefoundry autodiff %s:Stack --wrt x --recompute Stack.layers.1:h 2>&1 | filecheck %s --check-prefix=REFUSED29

# REFUSED29: {{^}}tilefoundry: error: {{.*}}slot 'layers' is indexed by a value that is not the loop index
"""A loop calls the next element of a ModuleList, not element t."""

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
        for t in range(2):
            h = layers[t + 1](h, w)
        return h
