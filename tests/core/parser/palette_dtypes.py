"""Palette index widths survive a DSL round trip."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="weights", target=cpu.Target())
class PaletteWeights:
    @func
    def weights(w4: ConstTensor[(3,), "f16p4"], w6: ConstTensor[(3,), "f16p6"], w8: ConstTensor[(3,), "f16p8"]):
        return w4, w6, w8

# RUN: roundtrip %s:PaletteWeights | filecheck %s
# CHECK: @module(entry="weights", target=cpu.Target())
# CHECK: class PaletteWeights:
# CHECK: @func
# CHECK: def weights(
# CHECK: w4: ConstTensor[(3,), "f16p4"],
# CHECK: w6: ConstTensor[(3,), "f16p6"],
# CHECK: w8: ConstTensor[(3,), "f16p8"]
# CHECK: ):
# CHECK: return (w4, w6, w8)
