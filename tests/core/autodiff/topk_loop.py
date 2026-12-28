# RUN: gradients %s:TopkLoop --wrt x,w --details | filecheck %s --check-prefix=CASE64 --match-full-lines
# RUN: tilefoundry autodiff %s:TopkLoop %t.case64.py --wrt x,w
# RUN: roundtrip %t.case64.py:TopkLoopForward
# RUN: roundtrip %t.case64.py:TopkLoopBackward
# RUN: as_script %t.case64.py:TopkLoopForward %t.case64.py:TopkLoopBackward > %t.printed
# RUN: diff %t.case64.py %t.printed

# CASE64: loops = 1
# CASE64: saved keys = ["pair[1]"]
# CASE64: saved["pair[1]"].shape length = 3
# CASE64: saved["pair[1]"].shape[0] = 3
# CASE64: saved["pair[1]"].shape[1] = 4
# CASE64: saved["pair[1]"].shape[2] = 4
"""A loop whose tuple-returning Op stacks only the field the backward reads."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class TopkLoop:
    @func
    def forward(x: Tensor[(4, 4), "f32"], w: Tensor[(4, 4), "f32"]):
        h = x
        for _ in range(3):
            pair = tf.topk(h, k=4, axis=-1)
            h = pair[0] + w
        return h
