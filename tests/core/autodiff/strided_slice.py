# RUN: roundtrip %s:StridedSlice
# RUN: not tilefoundry autodiff %s --wrt x 2>&1 | filecheck %s --check-prefix=REFUSED8

# REFUSED8: {{^}}tilefoundry: error: {{.*}}Slice with strides (2, 1) has no autodiff rule
"""A Slice that takes every second row, which InsertSlice cannot write back."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class StridedSlice:
    @func
    def forward(x: Tensor[(4, 3), "f32"]):
        return x[0:4:2, :] * 2.0
