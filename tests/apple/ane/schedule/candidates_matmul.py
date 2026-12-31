# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "product:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[1].line = "rows:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[1].refused[0].reason = "{{.*}}layout{{.*}}"
# CHECK-DAG: $.lines[2].line = "single:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[2].refused[0].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[1].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[2].candidates[{{[0-9]+}}].id = "T.ane.conv"

"""Matrix products offered to ANE as a 1x1 convolution of a channel-outer left operand.

ANE refuses a row-major left operand and fp32 operands.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_matmul", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_matmul(
        a: Tensor[(256, 2048), "f16", ((256, 2048), (1, 256)), "smem"],
        ar: Tensor[(256, 2048), "f16", ((256, 2048), (2048, 1)), "smem"],
        b: Tensor[(2048, 2048), "f16", ((2048, 2048), (2048, 1)), "gmem"],
        a32: Tensor[(256, 2048), "f32", ((256, 2048), (1, 256)), "smem"],
        b32: Tensor[(2048, 2048), "f32", ((2048, 2048), (2048, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            product = tf.matmul(a, b)
            rows = tf.matmul(ar, b)
            single = tf.matmul(a32, b32)
            return product, rows, single
