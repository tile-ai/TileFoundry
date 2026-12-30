# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.shuffle_fill({{\s*}}out,{{\s*}}x,{{\s*}}fill,{{\s*}}delta{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}modulo=8{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}dtype="i32"
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

from tests.apple.metal.schedule.Inputs.shuffle_fill_outside import Program as Program
