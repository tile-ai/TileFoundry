# RUN: roundtrip %s:Stack
# RUN: gradients %s:Stack --wrt x,ws --details | filecheck %s --check-prefix=CASE34 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case34.py --wrt x,ws
# RUN: roundtrip %t.case34.py:StackForward
# RUN: roundtrip %t.case34.py:StackBackward
# RUN: gradients %s:Stack --wrt x,ws --recompute Layer,Stack.layers.0:None,Stack.layers.2:None,Stack.layers.2:None --details | filecheck %s --check-prefix=CASE35 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case35.py --wrt x,ws --recompute Layer --recompute Stack.layers.0:None --recompute Stack.layers.2:None --recompute Stack.layers.2:None
# RUN: roundtrip %t.case35.py:StackForward
# RUN: roundtrip %t.case35.py:StackBackward
# RUN: gradients %s:Stack --wrt x,ws --recompute Stack.layers.0,Stack.layers.1,Stack.layers.2 --details | filecheck %s --check-prefix=CASE36 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case36.py --wrt x,ws --recompute Stack.layers.0 --recompute Stack.layers.1 --recompute Stack.layers.2
# RUN: roundtrip %t.case36.py:StackForward
# RUN: roundtrip %t.case36.py:StackBackward
# RUN: gradients %s:Stack --wrt x,ws --recompute Stack.layers.1:h,Stack.layers.2:h --details | filecheck %s --check-prefix=CASE37 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case37.py --wrt x,ws --recompute Stack.layers.1:h --recompute Stack.layers.2:h
# RUN: roundtrip %t.case37.py:StackForward
# RUN: roundtrip %t.case37.py:StackBackward
# RUN: gradients %s:Stack --wrt x,ws --recompute Stack.layers.1:h --details | filecheck %s --check-prefix=CASE38 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case38.py --wrt x,ws --recompute Stack.layers.1:h
# RUN: roundtrip %t.case38.py:StackForward
# RUN: roundtrip %t.case38.py:StackBackward
# RUN: gradients %s:Stack --wrt x,ws --recompute Stack.layers.1 --details | filecheck %s --check-prefix=CASE39 --match-full-lines
# RUN: tilefoundry autodiff %s:Stack %t.case39.py --wrt x,ws --recompute Stack.layers.1
# RUN: roundtrip %t.case39.py:StackForward
# RUN: roundtrip %t.case39.py:StackBackward

# CASE34: loops = 1
# CASE34: saved keys = ["h", "layers.*.saved[0]", "layers.*.saved[1]", "v4", "ws"]
# CASE34: slots keys = ["layers"]
# CASE34: slots.layers length = 3
# CASE34: slots.layers[0] = "LayerForward"
# CASE34: slots.layers[1] = "LayerForward"
# CASE34: slots.layers[2] = "LayerForward"

# CASE35: loops = 3
# CASE35: saved keys = ["h", "layers_0.*.saved[0]", "layers_0.*.saved[1]", "layers_2.*.saved[0]", "layers_2.*.saved[1]", "v8", "ws"]
# CASE35: slots keys = ["layers_0", "layers_1", "layers_2"]
# CASE35: slots.layers_0 length = 1
# CASE35: slots.layers_0[0] = "Layer_1Forward"
# CASE35: slots.layers_1 length = 1
# CASE35: slots.layers_1[0] = "LayerForward"
# CASE35: slots.layers_2 length = 1
# CASE35: slots.layers_2[0] = "Layer_1Forward"

# CASE36: loops = 1
# CASE36: saved keys = ["h", "v2", "ws"]
# CASE36: slots keys = ["layers"]
# CASE36: slots.layers length = 3
# CASE36: slots.layers[0] = "Layer_1Forward"
# CASE36: slots.layers[1] = "Layer_1Forward"
# CASE36: slots.layers[2] = "Layer_1Forward"

# CASE37: loops = 2
# CASE37: saved keys = ["h", "layers_0.*.saved[0]", "layers_0.*.saved[1]", "layers_1.*.saved[0]", "v6", "ws"]
# CASE37: slots keys = ["layers_0", "layers_1"]
# CASE37: slots.layers_0 length = 1
# CASE37: slots.layers_0[0] = "LayerForward"
# CASE37: slots.layers_1 length = 2
# CASE37: slots.layers_1[0] = "Layer_1Forward"
# CASE37: slots.layers_1[1] = "Layer_1Forward"

# CASE38: loops = 3
# CASE38: saved keys = ["h", "layers_0.*.saved[0]", "layers_0.*.saved[1]", "layers_1.*.saved[0]", "layers_2.*.saved[0]", "layers_2.*.saved[1]", "v9", "ws"]
# CASE38: slots keys = ["layers_0", "layers_1", "layers_2"]
# CASE38: slots.layers_0 length = 1
# CASE38: slots.layers_0[0] = "LayerForward"
# CASE38: slots.layers_1 length = 1
# CASE38: slots.layers_1[0] = "Layer_1Forward"
# CASE38: slots.layers_2 length = 1
# CASE38: slots.layers_2[0] = "LayerForward"

# CASE39: loops = 3
# CASE39: saved keys = ["h", "layers_0.*.saved[0]", "layers_0.*.saved[1]", "layers_2.*.saved[0]", "layers_2.*.saved[1]", "v8", "ws"]
# CASE39: slots keys = ["layers_0", "layers_1", "layers_2"]
# CASE39: slots.layers_0 length = 1
# CASE39: slots.layers_0[0] = "LayerForward"
# CASE39: slots.layers_1 length = 1
# CASE39: slots.layers_1[0] = "Layer_1Forward"
# CASE39: slots.layers_2 length = 1
# CASE39: slots.layers_2[0] = "LayerForward"
"""A loop calls element t of a ModuleList with the weights it picks for t."""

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
        for t in range(3):
            w = tf.reshape(tf.index_select(ws, tf.reshape(t, new_shape=(1,)), dim=0), new_shape=(3, 3))
            h = layers[t](h, w)
        return h * h
