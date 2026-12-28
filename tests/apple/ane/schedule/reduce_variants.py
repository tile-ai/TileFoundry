# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: aa0d082c725d3fd6bf521543864209f3aabf3175fd4d71b9a93e337e230af35d
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(2, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T0]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(2, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.00390625
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T0]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(2, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}square=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.reduce_variants import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        x = tf.cast(x, "f32")
        total = tf.reduce(x, axes=(2, 3), keepdim=True, kind=ReduceKind.SUM)
        mean = tf.cast(total / 256.0, "f16")
        shifted = tf.cast((tf.cast(mean, "f32") + 1.0) * 2.0, "f32")
        squares = tf.reduce(x * x, axes=(2, 3), keepdim=True, kind=ReduceKind.SUM)
        return tf.cast(tf.concat((total, shifted, squares), axis=1), "f16")
