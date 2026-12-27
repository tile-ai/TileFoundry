# RUN: tilefoundry autodiff %s:ParamView --wrt x --saved > %t.BUFFER4.table
# RUN: filecheck %s --input-file %t.BUFFER4.table --check-prefix=BUFFER4_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER4.table --check-prefix=BUFFER4_RULES --match-full-lines

# BUFFER4_VALUES-NOT: {{.+}}
# BUFFER4_VALUES: saved shape bytes layout buffer from
# BUFFER4_VALUES: held 512
# BUFFER4_VALUES-NEXT: parameters 3072
# BUFFER4_VALUES-NOT: {{.+}}

# BUFFER4_RULES-NOT: {{^(?!(?:head)[ \t])(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER4_RULES-NOT: {{^head[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!w(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# RUN: gradients %s:ParamView --wrt x,w
# RUN: tilefoundry autodiff %s:ParamView %t.case47.py --wrt x,w
# RUN: roundtrip %t.case47.py:ParamViewForward
# RUN: roundtrip %t.case47.py:ParamViewBackward
# RUN: as_script %t.case47.py:ParamViewForward %t.case47.py:ParamViewBackward > %t.printed
# RUN: diff %t.case47.py %t.printed

"""A saved value is a slice of a parameter: it keeps the parameter, which is held anyway."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class ParamView:
    @func
    def forward(x: Tensor[(8, 16), "f32"], w: Tensor[(16, 48), "f32"]):
        head = tf.slice(w, (0, 0), sizes=(16, 16), strides=(1, 1))
        h = tf.matmul(x, head)
        return h * h
