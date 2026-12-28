# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 2b11c8b368adb58ed43f6979a06bad36fd5627afd2463a4eab957e37ff656958
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T1]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}count_include_pad=False{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.AVG
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}ceil_mode=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T8]],{{\s*}}[[T9:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T10:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}ceil_mode=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}count_include_pad=False{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.AVG
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T10]],{{\s*}}[[T11:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.pool_variants import Program as Program
