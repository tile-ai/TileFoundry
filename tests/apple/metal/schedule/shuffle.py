# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.shuffle({{\s*}}out,{{\s*}}x,{{\s*}}one{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}kind=T.metal.ShuffleKind.ROTATE_DOWN{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="i32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.shuffle({{\s*}}out_1,{{\s*}}x,{{\s*}}five{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}kind=T.metal.ShuffleKind.BROADCAST{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="i32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.shuffle({{\s*}}out_2,{{\s*}}wide,{{\s*}}one{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}kind=T.metal.ShuffleKind.ROTATE_UP{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="u32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

from tests.apple.metal.schedule.Inputs.shuffle import Program as Program
