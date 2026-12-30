# RUN: roundtrip %s:NoRule
# RUN: not tilefoundry autodiff %s --wrt x 2>&1 | filecheck %s --check-prefix=REFUSED4

# REFUSED4: {{^}}tilefoundry: error: {{.*}}Tanh has no autodiff rule
# REFUSED4: {{.*}}no_rule.py:[[# @LINE + 11]] (r)
"""Tanh has no autodiff rule."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class NoRule:
    @func
    def forward(x: Tensor[(4, 3), "f32"]):
        r = tf.tanh(x)
        return r * x
