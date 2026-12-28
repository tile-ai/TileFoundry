# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR
# RUN: evaluate %s:Program %s:Reference

# CASE0_IMAGE: 15d9dfd2f7545740d24dda4639c7e160a98df224c6de7cd4dc765335241b7369
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}pre_scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=3.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}clamp=(0.0, 6.0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=-2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}abs=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}clamp=(0.0, 3.0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=-5.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}square=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T5]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.unary import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        one = tf.cast(1.0, "f16")
        two = tf.cast(2.0, "f16")
        three = tf.cast(3.0, "f16")
        five = tf.cast(5.0, "f16")
        clipped = tf.clamp(two * x + three, 0, 6)
        absolute = tf.clamp(tf.abs(clipped - two), 0, 3)
        centered = (absolute + one) * two - five
        return centered * centered
