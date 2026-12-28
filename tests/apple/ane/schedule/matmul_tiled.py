# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 19af0869e923f90989b58e3c05014f2fc5a151d7e68be4a13203ca0274175457
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR: T.ane.load({{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR: T.ane.bypass({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR: T.ane.conv({{\s*}}[[T2]],{{\s*}}w,{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR: T.ane.bypass({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]

from tests.apple.ane.schedule.Inputs.matmul_tiled import Program as Program
