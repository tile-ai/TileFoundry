# RUN: gradients %s:IndexAdd --wrt dst,src
# RUN: tilefoundry autodiff %s:IndexAdd %t.case18.py --wrt dst,src
# RUN: roundtrip %t.case18.py:IndexAddForward
# RUN: roundtrip %t.case18.py:IndexAddBackward
# RUN: as_script %t.case18.py:IndexAddForward %t.case18.py:IndexAddBackward > %t.printed
# RUN: diff %t.case18.py %t.printed

"""Rows added into a destination by an index, some rows named more than once."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class IndexAdd:
    @func
    def forward(dst: Tensor[(5, 3), "f32"], index: Tensor[(4,), "i64"], src: Tensor[(4, 3), "f32"]):
        out = tf.index_add(dst, index, src, dim=0)
        return out * out
