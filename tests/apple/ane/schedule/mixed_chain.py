# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 75389f3dc06070fe393120924b107677ae278845dbd4a89989898e428bf8e8d1
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T2]],{{\s*}}v,{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}abs=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T3]],{{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.ADD
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T5]],{{\s*}}w,{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T3]],{{\s*}}w,{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T8]],{{\s*}}[[T9:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.mixed_chain import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 16, 16, 16), "f16"], v: Tensor[(32, 16, 1, 1), "f16"], w: Tensor[(16, 32, 3, 3), "f16"]):
        h = tf.conv2d((tf.cast(x, "f32") + 1.0) * 2.0, tf.cast(v, "f32"), tf.zeros(Tensor[(32,), "f32"]), padding=(0, 0), stride=(1, 1), dilation=(1, 1), groups=1)
        w = tf.cast(w, "f32")
        b = tf.zeros(Tensor[(16,), "f32"])
        a = tf.conv2d(h + tf.abs(h), w, b, padding=(0, 0), stride=(1, 1), dilation=(1, 1), groups=1)
        r = tf.conv2d(h, w, b, padding=(0, 0), stride=(1, 1), dilation=(1, 1), groups=1)
        return tf.cast(tf.concat((a, r), axis=1) * 1.0000009536743164, "f16")
