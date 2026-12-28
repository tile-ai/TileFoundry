# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: not emit %t.case0.py 2>&1 | filecheck %s --check-prefix=CASE0_REFUSED
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_REFUSED: convolution weights and biases must be constant parameters or windows of them
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}w,{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}b{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.RELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T1]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.conv_relu import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"], w: Tensor[(32, 32, 3, 3), "f16"], b: Tensor[(32,), "f16"]):
        y = tf.conv2d(tf.cast(x, "f32"), tf.cast(w, "f32"), tf.cast(b, "f32"), padding=(1, 1), stride=(1, 1), dilation=(1, 1), groups=1)
        return tf.cast(tf.relu(y), "f16")
