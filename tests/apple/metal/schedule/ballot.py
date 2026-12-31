# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.ballot({{\s*}}out,{{\s*}}even
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

from tests.apple.metal.schedule.Inputs.ballot import Program as Program
