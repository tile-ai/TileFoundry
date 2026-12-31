# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "absolute:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.unary"
# CHECK-DAG: $.lines[1].line = "squared:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[0].id = "T.ane.unary"
# CHECK-DAG: $.lines[2].line = "negated:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[0].id = "T.ane.unary"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[3].candidates[{{[0-9]+}}].id = "T.ane.{{.*}}"

"""Absolute value, square and negation offered to ANE as one affine task with options.

ANE has no rounding.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_unary", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_unary(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (16384, 512, 32, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            absolute = tf.abs(x)
            squared = tf.square(x)
            negated = tf.neg(x)
            rounded = tf.round(x)
            return absolute, squared, negated, rounded
