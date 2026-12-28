# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR
# RUN: evaluate %s:Program %s:Reference

# CASE0_IMAGE: d9b733a63f17f3ff0304f7dfa348b25c2110cd174ec4295e254b36985575ee97
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR: T.ane.load({{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR: T.ane.unary({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR: T.ane.store({{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]

from tests.apple.ane.schedule.Inputs.unary_tiled import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 64, 128, 128), "f16"]):
        return x + tf.cast(1.0, "f16")
