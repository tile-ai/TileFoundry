# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "rectified:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.bypass"
# CHECK-DAG: $.lines[0].candidates[0].path[1].name = "nonlinear"
# CHECK-DAG: $.lines[0].candidates[0].path[1].value = "RELU"
# CHECK-DAG: $.lines[1].line = "single:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].refused[0].id = "T.ane.bypass"
# CHECK-DAG: $.lines[1].refused[0].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[{{[0-9]+}}].line = "squashed:{{[0-9]+}}"
# ABSENT-NOT: $.lines[1].candidates[{{[0-9]+}}].id = "T.ane.bypass"

"""ReLU offered to ANE as a nonlinear applied by a pass-through task.

ANE has no sigmoid, and refuses fp32 operands.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_activation", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_activation(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        xs: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            rectified = tf.relu(x)
            squashed = tf.sigmoid(x)
            single = tf.relu(xs)
            return rectified, squashed, single
