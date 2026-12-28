# RUN: gradients %s:Topk --wrt x --details | filecheck %s --check-prefix=CASE61 --match-full-lines
# RUN: tilefoundry autodiff %s:Topk %t.case61.py --wrt x
# RUN: roundtrip %t.case61.py:TopkForward
# RUN: roundtrip %t.case61.py:TopkBackward
# RUN: as_script %t.case61.py:TopkForward %t.case61.py:TopkBackward > %t.printed
# RUN: diff %t.case61.py %t.printed

# CASE61: saved keys = ["topk[1]", "values"]
# CASE61: saved["topk[1]"].shape length = 2
# CASE61: saved["topk[1]"].shape[0] = 4
# CASE61: saved["topk[1]"].shape[1] = 2
# CASE61: saved.values.shape length = 2
# CASE61: saved.values.shape[0] = 4
# CASE61: saved.values.shape[1] = 2
"""The largest values of each row; the indices are not differentiated."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Topk:
    @func
    def forward(x: Tensor[(4, 6), "f32"]):
        values, indices = tf.topk(x, k=2, axis=-1)
        return values * values
