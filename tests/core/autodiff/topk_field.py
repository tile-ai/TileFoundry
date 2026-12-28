# RUN: gradients %s:TopkField --wrt x,b --details | filecheck %s --check-prefix=CASE62 --match-full-lines
# RUN: tilefoundry autodiff %s:TopkField %t.case62.py --wrt x,b
# RUN: roundtrip %t.case62.py:TopkFieldForward
# RUN: roundtrip %t.case62.py:TopkFieldBackward
# RUN: as_script %t.case62.py:TopkFieldForward %t.case62.py:TopkFieldBackward > %t.printed
# RUN: diff %t.case62.py %t.printed
# RUN: gradients %s:TopkField --wrt x,b --recompute TopkField:pair --details | filecheck %s --check-prefix=CASE63 --match-full-lines
# RUN: tilefoundry autodiff %s:TopkField %t.case63.py --wrt x,b --recompute TopkField:pair
# RUN: roundtrip %t.case63.py:TopkFieldForward
# RUN: roundtrip %t.case63.py:TopkFieldBackward
# RUN: as_script %t.case63.py:TopkFieldForward %t.case63.py:TopkFieldBackward > %t.printed
# RUN: diff %t.case63.py %t.printed

# CASE62: saved keys = ["pair[1]"]
# CASE62: saved["pair[1]"].shape length = 2
# CASE62: saved["pair[1]"].shape[0] = 4
# CASE62: saved["pair[1]"].shape[1] = 2

# CASE63: saved keys = ["x"]
# CASE63: saved.x.shape length = 2
# CASE63: saved.x.shape[0] = 4
# CASE63: saved.x.shape[1] = 6
"""A tuple-returning Op whose backward reads only its second field."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class TopkField:
    @func
    def forward(x: Tensor[(4, 6), "f32"], b: Tensor[(4, 2), "f32"]):
        pair = tf.topk(x, k=2, axis=-1)
        return pair[0] + b
