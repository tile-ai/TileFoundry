# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: roundtrip %t.case0.py
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR
# RUN: evaluate %s:Program %s:Reference

# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.ldmatrix({{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}a{{(?:(?!T\.metal\.[a-z_]+\()[\s\S])*?}}transpose=True
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(
# CASE0_TIR: T.metal.stmatrix({{\s*}}out,{{\s*}}[[T0]]
# CASE0_TIR-NOT: T.metal.{{[a-z_]+}}(

from tests.apple.metal.schedule.Inputs.ldmatrix import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(2, 8, 8), "f32"]):
        return tf.transpose(a, perm=(0, 2, 1))
