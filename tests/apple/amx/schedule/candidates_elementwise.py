# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "half_mul:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[2].id = "T.amx.fma16"
# CHECK-DAG: $.lines[0].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[0].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[0].candidates[2].path[10].name = "skip_z"
# CHECK-DAG: $.lines[0].candidates[2].path[10].value = "True"
# CHECK-DAG: $.lines[1].line = "single_mul:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[2].id = "T.amx.fma32"
# CHECK-DAG: $.lines[1].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[1].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[1].candidates[2].path[10].name = "skip_z"
# CHECK-DAG: $.lines[1].candidates[2].path[10].value = "True"
# CHECK-DAG: $.lines[2].line = "double_mul:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[2].id = "T.amx.fma64"
# CHECK-DAG: $.lines[2].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[2].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[2].candidates[2].path[10].name = "skip_z"
# CHECK-DAG: $.lines[2].candidates[2].path[10].value = "True"
# CHECK-DAG: $.lines[3].line = "integer_mul:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].candidates[2].id = "T.amx.mac16"
# CHECK-DAG: $.lines[3].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[3].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[3].candidates[2].path[9].name = "skip_z"
# CHECK-DAG: $.lines[3].candidates[2].path[9].value = "True"
# CHECK-DAG: $.lines[10].line = "half_neg:{{[0-9]+}}"
# CHECK-DAG: $.lines[10].candidates[1].id = "T.amx.fms16"
# CHECK-DAG: $.lines[10].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[10].candidates[1].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[10].candidates[1].path[9].name = "skip_y"
# CHECK-DAG: $.lines[10].candidates[1].path[9].value = "True"
# CHECK-DAG: $.lines[10].candidates[1].path[10].name = "skip_z"
# CHECK-DAG: $.lines[10].candidates[1].path[10].value = "True"
# CHECK-DAG: $.lines[11].line = "single_neg:{{[0-9]+}}"
# CHECK-DAG: $.lines[11].candidates[1].id = "T.amx.fms32"
# CHECK-DAG: $.lines[11].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[11].candidates[1].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[11].candidates[1].path[9].name = "skip_y"
# CHECK-DAG: $.lines[11].candidates[1].path[9].value = "True"
# CHECK-DAG: $.lines[11].candidates[1].path[10].name = "skip_z"
# CHECK-DAG: $.lines[11].candidates[1].path[10].value = "True"
# CHECK-DAG: $.lines[12].line = "double_neg:{{[0-9]+}}"
# CHECK-DAG: $.lines[12].candidates[1].id = "T.amx.fms64"
# CHECK-DAG: $.lines[12].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[12].candidates[1].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[12].candidates[1].path[9].name = "skip_y"
# CHECK-DAG: $.lines[12].candidates[1].path[9].value = "True"
# CHECK-DAG: $.lines[12].candidates[1].path[10].name = "skip_z"
# CHECK-DAG: $.lines[12].candidates[1].path[10].value = "True"
# CHECK-DAG: $.lines[1].candidates[1].id = "T.amx.vecfp_v2"
# CHECK-DAG: $.lines[1].candidates[1].path[5].name = "alu"
# CHECK-DAG: $.lines[1].candidates[1].path[5].value = "PRODUCT"
# CHECK-DAG: $.lines[1].candidates[1].path[0].name = "fp_mode"
# CHECK-DAG: $.lines[1].candidates[1].path[0].value = "F32"
# CHECK-DAG: $.lines[3].candidates[1].id = "T.amx.vecint_v2"
# CHECK-DAG: $.lines[3].candidates[1].path[0].name = "alu"
# CHECK-DAG: $.lines[3].candidates[1].path[0].value = "PRODUCT"
# CHECK-DAG: $.lines[4].line = "single_add:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].candidates[1].id = "T.amx.vecfp_v2"
# CHECK-DAG: $.lines[4].candidates[1].path[5].name = "alu"
# CHECK-DAG: $.lines[4].candidates[1].path[5].value = "ADD_X"
# CHECK-DAG: $.lines[4].candidates[1].path[0].name = "fp_mode"
# CHECK-DAG: $.lines[4].candidates[1].path[0].value = "F32"
# CHECK-DAG: $.lines[8].line = "single_min:{{[0-9]+}}"
# CHECK-DAG: $.lines[8].candidates[1].id = "T.amx.vecfp_v2"
# CHECK-DAG: $.lines[8].candidates[1].path[5].name = "alu"
# CHECK-DAG: $.lines[8].candidates[1].path[5].value = "MIN"
# CHECK-DAG: $.lines[8].candidates[1].path[0].name = "fp_mode"
# CHECK-DAG: $.lines[8].candidates[1].path[0].value = "F32"
# CHECK-DAG: $.lines[9].line = "single_max:{{[0-9]+}}"
# CHECK-DAG: $.lines[9].candidates[1].id = "T.amx.vecfp_v2"
# CHECK-DAG: $.lines[9].candidates[1].path[5].name = "alu"
# CHECK-DAG: $.lines[9].candidates[1].path[5].value = "MAX"
# CHECK-DAG: $.lines[9].candidates[1].path[0].name = "fp_mode"
# CHECK-DAG: $.lines[9].candidates[1].path[0].value = "F32"
# CHECK-DAG: $.lines[4].candidates[2].id = "T.amx.fma32"
# CHECK-DAG: $.lines[4].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[4].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[4].candidates[2].path[9].name = "skip_y"
# CHECK-DAG: $.lines[4].candidates[2].path[9].value = "True"
# CHECK-DAG: $.lines[4].candidates[2].path[10].name = "skip_z"
# CHECK-DAG: $.lines[4].candidates[2].path[10].value = "False"
# CHECK-DAG: $.lines[5].line = "single_sub:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].candidates[1].id = "T.amx.fms32"
# CHECK-DAG: $.lines[5].candidates[1].path[0].name = "mode"
# CHECK-DAG: $.lines[5].candidates[1].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[5].candidates[1].path[9].name = "skip_y"
# CHECK-DAG: $.lines[5].candidates[1].path[9].value = "True"
# CHECK-DAG: $.lines[5].candidates[1].path[10].name = "skip_z"
# CHECK-DAG: $.lines[5].candidates[1].path[10].value = "False"
# CHECK-DAG: $.lines[6].line = "integer_add:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].candidates[2].id = "T.amx.mac16"
# CHECK-DAG: $.lines[6].candidates[2].path[0].name = "mode"
# CHECK-DAG: $.lines[6].candidates[2].path[0].value = "VECTOR"
# CHECK-DAG: $.lines[6].candidates[2].path[8].name = "skip_y"
# CHECK-DAG: $.lines[6].candidates[2].path[8].value = "True"
# CHECK-DAG: $.lines[6].candidates[2].path[9].name = "skip_z"
# CHECK-DAG: $.lines[6].candidates[2].path[9].value = "False"
# CHECK-DAG: $.lines[7].line = "integer_sub:{{[0-9]+}}"
# CHECK-DAG: $.lines[7].candidates[1].id = "T.amx.vecint_v2"
# CHECK-DAG: $.lines[7].candidates[1].path[0].name = "alu"
# CHECK-DAG: $.lines[7].candidates[1].path[0].value = "SUB_SUM"
# CHECK-DAG: $.lines[7].candidates[1].path[14].name = "mask"
# CHECK-DAG: $.lines[7].candidates[1].path[14].value = "5"
# CHECK-DAG: $.lines[7].candidates[1].path[13].name = "shift"
# CHECK-DAG: $.lines[7].candidates[1].path[13].value = "0"
# CHECK-DAG: $.lines[13].line = "unsigned_mul:{{[0-9]+}}"
# CHECK-DAG: $.lines[13].refused[1].id = "T.amx.fma16"
# CHECK-DAG: $.lines[13].refused[1].reason = "{{.*}}{{.+}}{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro"
# CHECK-DAG: $.lines[0].scope = "per thread"
# CHECK-DAG: $.lines[1].scope = "per thread"
# CHECK-DAG: $.lines[2].scope = "per thread"
# CHECK-DAG: $.lines[3].scope = "per thread"
# CHECK-DAG: $.lines[4].scope = "per thread"
# CHECK-DAG: $.lines[5].scope = "per thread"
# CHECK-DAG: $.lines[6].scope = "per thread"
# CHECK-DAG: $.lines[7].scope = "per thread"
# CHECK-DAG: $.lines[8].scope = "per thread"
# CHECK-DAG: $.lines[9].scope = "per thread"
# CHECK-DAG: $.lines[10].scope = "per thread"
# CHECK-DAG: $.lines[11].scope = "per thread"
# CHECK-DAG: $.lines[12].scope = "per thread"
# CHECK-DAG: $.lines[13].scope = "per thread"
# ABSENT-NOT: $.lines[13].candidates[{{[0-9]+}}].id = "T.amx.fma16"

"""Pointwise HIR inputs are authored independently of AMX operand Patterns."""
from tilefoundry.dsl import *
from tilefoundry_apple import amx


@module(entry="hir_elementwise", target=amx.Target(), topologies=(Topology("thread", 12),))
class Program:
    @func
    def hir_elementwise(
        h: Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"],
        h2: Tensor[(1, 32), "f16", ((1, 32), (0, 1)), "rmem"],
        s: Tensor[(1, 16), "f32", ((1, 16), (0, 1)), "rmem"],
        s2: Tensor[(1, 16), "f32", ((1, 16), (0, 1)), "rmem"],
        d: Tensor[(1, 8), "f64", ((1, 8), (0, 1)), "rmem"],
        d2: Tensor[(1, 8), "f64", ((1, 8), (0, 1)), "rmem"],
        i: Tensor[(1, 32), "i16", ((1, 32), (0, 1)), "rmem"],
        i2: Tensor[(1, 32), "i16", ((1, 32), (0, 1)), "rmem"],
        u: Tensor[(1, 32), "u16", ((1, 32), (0, 1)), "rmem"],
    ):
        with Mesh(("thread",), layout=(4,), names=("worker",)) as _threads:
            half_mul = tf.mul(h, h2)
            single_mul = tf.mul(s, s2)
            double_mul = tf.mul(d, d2)
            integer_mul = tf.mul(i, i2)
            single_add = tf.add(s, s2)
            single_sub = tf.sub(s, s2)
            integer_add = tf.add(i, i2)
            integer_sub = tf.sub(i, i2)
            single_min = tf.min(s, s2)
            single_max = tf.max(s, s2)
            half_neg = tf.neg(h)
            single_neg = tf.neg(s)
            double_neg = tf.neg(d)
            unsigned_mul = tf.mul(u, u)
            return half_mul, single_mul, double_mul, integer_mul, single_add, single_sub, integer_add, integer_sub, single_min, single_max, half_neg, single_neg, double_neg, unsigned_mul
