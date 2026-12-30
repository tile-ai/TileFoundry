# RUN: gradients %s:LoopTwoCarries --wrt a0,b0,w
# RUN: tilefoundry autodiff %s:LoopTwoCarries %t.case27.py --wrt a0,b0,w
# RUN: roundtrip %t.case27.py:LoopTwoCarriesForward
# RUN: roundtrip %t.case27.py:LoopTwoCarriesBackward
# RUN: roundtrip %t.case27.py:LoopTwoCarriesForward %t.case27.py:LoopTwoCarriesBackward

"""Two carries that read each other, in a range loop that starts at 1 with step 2."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class LoopTwoCarries:
    @func
    def forward(a0: Tensor[(2, 3), "f32"], b0: Tensor[(2, 3), "f32"], w: Tensor[(2, 3), "f32"]):
        a = a0
        b = b0
        for _ in range(1, 7, 2):
            a = a * b + w
            b = b * tf.sigmoid(a)
        return a * b
