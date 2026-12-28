# RUN: gradients %s:Activations --wrt x
# RUN: tilefoundry autodiff %s:Activations %t.case57.py --wrt x
# RUN: roundtrip %t.case57.py:ActivationsForward
# RUN: roundtrip %t.case57.py:ActivationsBackward
# RUN: as_script %t.case57.py:ActivationsForward %t.case57.py:ActivationsBackward > %t.printed
# RUN: diff %t.case57.py %t.printed

"""Sigmoid, Silu and Softplus of one input."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Activations:
    @func
    def forward(x: Tensor[(4, 5), "f32"]):
        return tf.sigmoid(x) * tf.silu(x) + tf.softplus(x * 3.0)
