# RUN: roundtrip %s:Rebound
# RUN: tilefoundry autodiff %s:Rebound --wrt x --saved > %t.BUFFER5.table
# RUN: filecheck %s --input-file %t.BUFFER5.table --check-prefix=BUFFER5_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER5.table --check-prefix=BUFFER5_RULES --match-full-lines

# BUFFER5_VALUES-NOT: {{.+}}
# BUFFER5_VALUES: saved shape bytes layout buffer from
# BUFFER5_VALUES: held 96
# BUFFER5_VALUES-NEXT: parameters 48
# BUFFER5_VALUES-NOT: {{.+}}

# BUFFER5_RULES-NOT: {{^(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# RUN: not tilefoundry autodiff %s --wrt x --recompute Rebound.forward:h 2>&1 | filecheck %s --check-prefix=REFUSED16

# REFUSED16: {{^}}tilefoundry: error: {{.*}}2 values are named 'h'
"""The name h is bound to two values."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Rebound:
    @func
    def forward(x: Tensor[(4, 3), "f32"]):
        h = x * x
        h = h * h
        return h * x
