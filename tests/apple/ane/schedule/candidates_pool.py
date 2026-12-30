# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "maximum:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[1].line = "average:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[2].line = "padded:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[3].line = "ceiled:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].candidates[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[6].line = "ceiled_valid:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].candidates[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[4].line = "wide_step:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].refused[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[4].refused[0].reason = "{{.*}}stride{{.*}}"
# CHECK-DAG: $.lines[5].line = "ceiled_average:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].refused[0].id = "T.ane.pool"
# CHECK-DAG: $.lines[5].refused[0].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[4].candidates[{{[0-9]+}}].id = "T.ane.pool"
# ABSENT-NOT: $.lines[5].candidates[{{[0-9]+}}].id = "T.ane.pool"

"""Max and average pooling offered to ANE, with padding and ceil mode.

ANE refuses a stride beyond the engine's strides. A ceil-mode average divides an
overhanging window by its valid elements only when padding is not counted.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_pool", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_pool(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            maximum = tf.max_pool2d(x, kernel_size=(2, 2), stride=(2, 2))
            average = tf.avg_pool2d(x, kernel_size=(2, 2), stride=(2, 2))
            padded = tf.max_pool2d(x, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
            ceiled = tf.max_pool2d(x, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True)
            wide_step = tf.max_pool2d(x, kernel_size=(5, 5), stride=(3, 3))
            ceiled_average = tf.avg_pool2d(x, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True)
            ceiled_valid = tf.avg_pool2d(
                x, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True, count_include_pad=False
            )
            return maximum, average, padded, ceiled, wide_step, ceiled_average, ceiled_valid
