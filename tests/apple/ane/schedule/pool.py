# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 4e852695698d625262579ecccd488576f0ffb81cef98f86455d831ec23196ab4
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.AVG
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T1]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.pool import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        """Round the pooling reciprocal to binary16 before applying it."""
        x = tf.cast(x, "f32")
        bias = tf.zeros(Tensor[(32,), "f32"])
        weights = tf.full_like(tf.zeros(Tensor[(32, 1, 3, 3), "f32"]), value=1.0)
        sums = tf.conv2d(x, weights, bias, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=32)
        return tf.cast(sums * 0.111083984375 * 1.0000009536743164, "f16")
