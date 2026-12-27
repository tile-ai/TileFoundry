# RUN: gradients %s:LoopEmpty --wrt x,w
# RUN: tilefoundry autodiff %s:LoopEmpty %t.case22.py --wrt x,w
# RUN: roundtrip %t.case22.py:LoopEmptyForward
# RUN: roundtrip %t.case22.py:LoopEmptyBackward
# RUN: as_script %t.case22.py:LoopEmptyForward %t.case22.py:LoopEmptyBackward > %t.printed
# RUN: diff %t.case22.py %t.printed

"""A loop that runs no iteration: its carry passes through."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class LoopEmpty:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(4, 3), "f32"]):
        h = x * x
        for _ in range(3, 3):
            h = h * w
        return h
