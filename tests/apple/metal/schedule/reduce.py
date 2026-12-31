# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.reduce({{\s*}}out,{{\s*}}x{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="i32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.reduce({{\s*}}out_1,{{\s*}}x{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}kind=T.metal.ReduceKind.MAX{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="i32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.reduce({{\s*}}out_2,{{\s*}}wide{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}kind=T.metal.ReduceKind.MAX{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="u32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.reduce({{\s*}}out_3,{{\s*}}partial
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

from tests.apple.metal.schedule.Inputs.reduce import Program as Program
