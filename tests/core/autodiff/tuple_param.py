# RUN: gradients %s:TupleParam --wrt w,x
# RUN: tilefoundry autodiff %s:TupleParam %t.case66.py --wrt w,x
# RUN: roundtrip %t.case66.py:TupleParamForward
# RUN: roundtrip %t.case66.py:TupleParamBackward
# RUN: as_script %t.case66.py:TupleParamForward %t.case66.py:TupleParamBackward > %t.printed
# RUN: diff %t.case66.py %t.printed

"""Weights passed as one tuple parameter, read by index."""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class TupleParam:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tuple[Tensor[(3, 3), "f32"], Tuple[Tensor[(3,), "f32"]]]):
        h = tf.matmul(x, w[0]) + w[1][0]
        return h * h
