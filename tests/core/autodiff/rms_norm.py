# RUN: gradients %s:RmsNorm --wrt x,w
# RUN: tilefoundry autodiff %s:RmsNorm %t.case53.py --wrt x,w
# RUN: roundtrip %t.case53.py:RmsNormForward
# RUN: roundtrip %t.case53.py:RmsNormBackward
# RUN: as_script %t.case53.py:RmsNormForward %t.case53.py:RmsNormBackward > %t.printed
# RUN: diff %t.case53.py %t.printed

"""RMSNorm over the last axis, both the input and the weight trained."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class RmsNorm:
    @func
    def forward(x: Tensor[(4, 6), "f32"], w: Tensor[(6,), "f32"]):
        return tf.rms_norm(x, w, eps=1e-5) * x
