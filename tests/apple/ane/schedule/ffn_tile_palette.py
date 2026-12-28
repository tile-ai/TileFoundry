# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: a714adc6eb91523206c5bc26fe7eac6acd05cd60847dea1231a6dd17e84b0768
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T9:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T10:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T11:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T12:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T13:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T14:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T15:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T16:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T13]],{{\s*}}[[T17:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T18:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T19:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T13]],{{\s*}}[[T20:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T21:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T22:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T13]],{{\s*}}[[T23:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T24:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T25:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T26:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T0]],{{\s*}}[[T27:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.ADD
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T27]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.ffn_tile_palette import Program as Program
