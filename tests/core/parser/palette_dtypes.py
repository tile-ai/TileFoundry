"""Palette index widths survive a DSL round trip."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="weights", target=cpu.Target())
class PaletteWeights:
    @func
    def weights(w4: ConstTensor[(3,), "f16p4"], w6: ConstTensor[(3,), "f16p6"], w8: ConstTensor[(3,), "f16p8"]):
        return w4, w6, w8

# RUN: roundtrip %s:PaletteWeights | filecheck %s
# CHECK: "f16p4"
# CHECK: "f16p6"
# CHECK: "f16p8"
