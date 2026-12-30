# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "total:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[1].line = "largest:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[2].line = "smallest:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[4].line = "width:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].candidates[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[5].line = "flat:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].candidates[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[3].line = "mean:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].refused[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[3].refused[0].reason = "{{.*}}kind{{.*}}"
# CHECK-DAG: $.lines[6].line = "channels:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].refused[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[6].refused[0].reason = "{{.*}}axes{{.*}}"
# CHECK-DAG: $.lines[7].line = "height:{{[0-9]+}}"
# CHECK-DAG: $.lines[7].refused[0].id = "T.ane.reduce"
# CHECK-DAG: $.lines[7].refused[0].reason = "{{.*}}axes{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[3].candidates[{{[0-9]+}}].id = "T.ane.reduce"
# ABSENT-NOT: $.lines[6].candidates[{{[0-9]+}}].id = "T.ane.reduce"
# ABSENT-NOT: $.lines[7].candidates[{{[0-9]+}}].id = "T.ane.reduce"

"""Sum, maximum and minimum reductions offered to ANE over the spatial axes or the width.

ANE refuses a mean, and a reduction over the channel axis or the height alone.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_reduce", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_reduce(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            total = tf.reduce(x, axes=(2, 3), keepdim=True, kind=ReduceKind.SUM)
            largest = tf.reduce(x, axes=(2, 3), keepdim=True, kind=ReduceKind.MAX)
            smallest = tf.reduce(x, axes=(2, 3), keepdim=True, kind=ReduceKind.MIN)
            mean = tf.reduce(x, axes=(2, 3), keepdim=True, kind=ReduceKind.MEAN)
            width = tf.reduce(x, axes=(3,), keepdim=True, kind=ReduceKind.SUM)
            flat = tf.reduce(x, axes=(2, 3), keepdim=False, kind=ReduceKind.SUM)
            channels = tf.reduce(x, axes=(1,), keepdim=True, kind=ReduceKind.SUM)
            height = tf.reduce(x, axes=(2,), keepdim=True, kind=ReduceKind.SUM)
            return total, largest, smallest, mean, width, flat, channels, height
