# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: b6dff75cf11f805aef6db7c3f64df23dfdaecd0b916c3e12938cb7955db9b92c
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}wide,{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}b
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T1]],{{\s*}}down,{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}wide,{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}b
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}padded,{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.conv_wide import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        x: Tensor[(1, 32, 16, 16), "f16"],
        wide: Tensor[(640, 32, 1, 1), "f16"],
        b: Tensor[(640,), "f16"],
        down: Tensor[(32, 640, 1, 1), "f16"],
        padded: Tensor[(128, 32, 3, 3), "f16"],
    ):
        """Each integer convolution sum is exact. Half-way results narrow away from zero."""
        x = tf.cast(x, "f32")
        y = tf.conv2d(x, tf.cast(wide, "f32"), tf.cast(b, "f32"), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        z = tf.conv2d(y, tf.cast(down, "f32"), tf.zeros(Tensor[(32,), "f32"]), stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        other = tf.conv2d(x, tf.cast(padded, "f32"), tf.zeros(Tensor[(128,), "f32"]), stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1)
        return tf.cast(tf.concat((y, z, other), axis=1) * 1.0000009536743164, "f16")
