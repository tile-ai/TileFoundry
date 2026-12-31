# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "swapped:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[1].id = "T.ane.bypass"
# CHECK-DAG: $.lines[0].candidates[1].path[0].name = "perm"
# CHECK-DAG: $.lines[0].candidates[1].path[0].value = "(2, 1, 0)"
# CHECK-DAG: $.lines[1].line = "rotated:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[1].id = "T.ane.bypass"
# CHECK-DAG: $.lines[1].candidates[1].path[0].name = "perm"
# CHECK-DAG: $.lines[1].candidates[1].path[0].value = "(1, 2, 0)"
# CHECK-DAG: $.lines[2].line = "batch:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].refused[0].id = "T.ane.bypass"
# CHECK-DAG: $.lines[2].refused[0].reason = "{{.*}}perm{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[2].candidates[{{[0-9]+}}].id = "T.ane.bypass"

"""Permutations of the channel, height and width axes offered to ANE as a pass-through task.

ANE refuses a permutation of the batch axis.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_transpose", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_transpose(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            swapped = tf.transpose(x, perm=(0, 3, 2, 1))
            rotated = tf.transpose(x, perm=(0, 2, 3, 1))
            batch = tf.transpose(x, perm=(1, 0, 2, 3))
            return swapped, rotated, batch
