# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: f593b13da77afbb18386c64846dbeb9fc7047f888be6d50b957b9b9084ad0d91
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(2, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T0]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(2, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}square=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.00390625{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}post=T.ane.Post.RSQRT
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.reduce_rows import Program as Program
