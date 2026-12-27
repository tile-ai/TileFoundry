# RUN: gradients %s:RepeatInterleave --wrt x
# RUN: tilefoundry autodiff %s:RepeatInterleave %t.case51.py --wrt x
# RUN: roundtrip %t.case51.py:RepeatInterleaveForward
# RUN: roundtrip %t.case51.py:RepeatInterleaveBackward
# RUN: as_script %t.case51.py:RepeatInterleaveForward %t.case51.py:RepeatInterleaveBackward > %t.printed
# RUN: diff %t.case51.py %t.printed

"""Each element repeated along an inner axis."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class RepeatInterleave:
    @func
    def forward(x: Tensor[(2, 3, 4), "f32"]):
        repeated = tf.repeat_interleave(x, repeats=2, axis=1)
        return repeated * repeated
