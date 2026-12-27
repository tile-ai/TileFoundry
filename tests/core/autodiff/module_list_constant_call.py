# RUN: gradients %s:Stack --wrt x,w --recompute Stack.layers.1:h --details | filecheck %s --check-prefix=CASE33 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case33.py --wrt x,w --recompute Stack.layers.1:h
# RUN: roundtrip %t.case33.py:StackForward
# RUN: roundtrip %t.case33.py:StackBackward
# RUN: as_script %t.case33.py:StackForward %t.case33.py:StackBackward > %t.printed
# RUN: diff %t.case33.py %t.printed

# CASE33: slots keys = ["layers_0", "layers_1", "layers_2"]
# CASE33: slots.layers_0 length = 1
# CASE33: slots.layers_0[0] = "LayerForward"
# CASE33: slots.layers_1 length = 1
# CASE33: slots.layers_1[0] = "Layer_1Forward"
# CASE33: slots.layers_2 length = 1
# CASE33: slots.layers_2[0] = "LayerForward"
"""Layer 0 of a ModuleList is called by its index; a loop from 1 calls the rest."""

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
        h = layers[0](x, w)
        for t in range(1, 3):
            h = layers[t](h, w)
        return h
