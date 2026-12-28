# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 4b892931f17ff12b4415155de68ec9112d2b33b96ff57d3d1096ae0d4e15fe05
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T2]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.conv_split import Program as Program
