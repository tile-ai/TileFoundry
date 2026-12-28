# RUN: gradients %s:VoidCallee --wrt x
# RUN: tilefoundry autodiff %s:VoidCallee %t.case68.py --wrt x
# RUN: roundtrip %t.case68.py:VoidCalleeForward
# RUN: roundtrip %t.case68.py:VoidCalleeBackward
# RUN: as_script %t.case68.py:VoidCalleeForward %t.case68.py:VoidCalleeBackward > %t.printed
# RUN: diff %t.case68.py %t.printed

"""A callee that returns the empty tuple: its forward returns only its saved tuple."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class VoidCallee:
    @func
    def nothing(x: Tensor[(4,), "f32"]):
        return ()

    @func
    def forward(x: Tensor[(4,), "f32"]):
        n = nothing(x)
        return x * x, n
