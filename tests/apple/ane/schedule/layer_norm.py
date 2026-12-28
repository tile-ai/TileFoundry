# RUN: evaluate %s:Program %s:Reference --rtol 0.00390625 --atol 0.00390625
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 38dcf6f1d5b5f51f0c81b2933830d72c4ae055d7f64e133207c3311175586aef
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(3,){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.03125{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}to_width=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T0]],{{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.SUB
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(3,){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}square=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.03125{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}post=T.ane.Post.RSQRT{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}epsilon=1e-05{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}to_width=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T3]],{{\s*}}[[T5]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.MUL
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.layer_norm import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 1, 64), "f16"]):
        x = tf.cast(x, "f32")
        mean = tf.reduce(x, axes=(1,), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1,), keepdim=True, kind=ReduceKind.MEAN)
        return tf.cast(centered * tf.rsqrt(variance + 1e-5), "f16")
