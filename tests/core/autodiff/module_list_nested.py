# RUN: roundtrip %s:Stack
# RUN: gradients %s:Stack --wrt x,ws --recompute Stack.layers.1:h --details | filecheck %s --check-prefix=CASE40 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case40.py --wrt x,ws --recompute Stack.layers.1:h
# RUN: roundtrip %t.case40.py:StackForward
# RUN: roundtrip %t.case40.py:StackBackward

# CASE40: loops = 4
# CASE40: slots keys = ["layers_0", "layers_1", "layers_2"]
# CASE40: slots.layers_0 length = 1
# CASE40: slots.layers_0[0] = "LayerForward"
# CASE40: slots.layers_1 length = 1
# CASE40: slots.layers_1[0] = "Layer_1Forward"
# CASE40: slots.layers_2 length = 1
# CASE40: slots.layers_2[0] = "LayerForward"
"""The loop over the elements of a ModuleList runs inside a loop over two microbatches."""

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
    def forward(x: Tensor[(4, 3), "f32"], ws: Tensor[(3, 3, 3), "f32"]):
        h = x
        for m in range(2):
            for t in range(3):
                w = tf.reshape(tf.index_select(ws, tf.reshape(t, new_shape=(1,)), dim=0), new_shape=(3, 3))
                h = layers[t](h, w)
        return h * h
