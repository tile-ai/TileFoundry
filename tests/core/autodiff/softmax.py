# RUN: gradients %s:Softmax --wrt x
# RUN: tilefoundry autodiff %s:Softmax %t.case59.py --wrt x
# RUN: roundtrip %t.case59.py:SoftmaxForward
# RUN: roundtrip %t.case59.py:SoftmaxBackward
# RUN: as_script %t.case59.py:SoftmaxForward %t.case59.py:SoftmaxBackward > %t.printed
# RUN: diff %t.case59.py %t.printed

"""SoftMax along an axis that is not the last."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Softmax:
    @func
    def forward(x: Tensor[(4, 5, 3), "f32"]):
        return tf.softmax(x, axis=1) * x
