# RUN: evaluate %s:Program %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 002f06737ae16e524fa003bb9dc6911d00ec77560e6ffae9bdae24fe4179205e
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR: T.ane.load({{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR: T.ane.bypass({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR: T.ane.conv({{\s*}}[[T2]],{{\s*}}w,{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR: T.ane.bypass({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]

from tests.apple.ane.schedule.Inputs.matmul_tiled import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(1, 64, 8, 16), "f16"], w: Tensor[(16, 16, 1, 1), "f16"]):
        w = tf.reshape(tf.cast(w, "f32"), (16, 16))
        return tf.cast(tf.matmul(tf.cast(a, "f32"), w, b_layout="NK"), "f16")
