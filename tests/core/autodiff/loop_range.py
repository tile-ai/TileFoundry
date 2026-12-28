# RUN: gradients %s:LoopRange --wrt x,w,h0 --details | filecheck %s --check-prefix=STACKS --match-full-lines
# RUN: tilefoundry autodiff %s:LoopRange %t.case24.py --wrt x,w,h0
# RUN: roundtrip %t.case24.py:LoopRangeForward
# RUN: roundtrip %t.case24.py:LoopRangeBackward
# RUN: as_script %t.case24.py:LoopRangeForward %t.case24.py:LoopRangeBackward > %t.printed
# RUN: diff %t.case24.py %t.printed
# RUN: not tilefoundry autodiff %s --wrt x --recompute LoopRange.forward:row 2>&1 | filecheck %s --check-prefix=REFUSED7

# REFUSED7: {{^}}tilefoundry: error: {{.*}}'row' is computed inside a loop
# STACKS: saved keys = ["h", "v0", "v3", "w"]
# STACKS: saved.h.origin = "stack of 5: carry"
# STACKS: saved.h.shape[0] = 5
# STACKS: saved.v0.origin = "{{(?!parameter")[^"]*}}"
# STACKS: saved.v3.origin = "{{(?!parameter")[^"]*}}"
# STACKS: saved.w.origin = "parameter"
# STACKS: saved.w.shape length = 1
# STACKS: saved.w.shape[0] = 3

"""A range loop with one carry, reading one row of x per step and a loop-invariant weight."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class LoopRange:
    @func
    def forward(x: Tensor[(5, 3), "f32"], w: Tensor[(3,), "f32"], h0: Tensor[(1, 3), "f32"]):
        h = h0
        for t in range(5):
            row = tf.index_select(x, tf.reshape(t, new_shape=(1,)), dim=0)
            h = tf.exp(-h * w) * h + row
        return h
