# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "added:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[0].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[0].candidates[0].path[0].value = "ADD"
# CHECK-DAG: $.lines[1].line = "subtracted:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[1].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[1].candidates[0].path[0].value = "SUB"
# CHECK-DAG: $.lines[2].line = "multiplied:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[2].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[2].candidates[0].path[0].value = "MUL"
# CHECK-DAG: $.lines[3].line = "smaller:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[3].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[3].candidates[0].path[0].value = "MIN"
# CHECK-DAG: $.lines[4].line = "larger:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[4].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[4].candidates[0].path[0].value = "MAX"
# CHECK-DAG: $.lines[5].line = "divided:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].refused[1].id = "T.ane.binary"
# CHECK-DAG: $.lines[5].refused[1].reason = "{{.*}}kind{{.*}}"
# CHECK-DAG: $.lines[6].line = "broadcast:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].refused[1].id = "T.ane.binary"
# CHECK-DAG: $.lines[6].refused[1].reason = "{{.*}}shape{{.*}}"
# CHECK-DAG: $.lines[7].line = "channel_broadcast:{{[0-9]+}}"
# CHECK-DAG: $.lines[7].candidates[0].id = "T.ane.binary"
# CHECK-DAG: $.lines[7].candidates[0].path[0].name = "kind"
# CHECK-DAG: $.lines[7].candidates[0].path[0].value = "ADD"
# CHECK-DAG: $.lines[8].line = "single:{{[0-9]+}}"
# CHECK-DAG: $.lines[8].refused[1].id = "T.ane.binary"
# CHECK-DAG: $.lines[8].refused[1].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[5].candidates[{{[0-9]+}}].id = "T.ane.binary"
# ABSENT-NOT: $.lines[6].candidates[{{[0-9]+}}].id = "T.ane.binary"
# ABSENT-NOT: $.lines[8].candidates[{{[0-9]+}}].id = "T.ane.binary"

"""Element-wise add, subtract, multiply, minimum and maximum offered to ANE.

ANE accepts broadcasting a single channel and refuses spatial broadcasting, division and fp32.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_binary", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_binary(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        y: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        c: Tensor[(1, 32, 1, 1), "f16", ((1, 32, 1, 1), (32, 1, 1, 1)), "smem"],
        channel: Tensor[(1, 1, 16, 16), "f16", ((1, 1, 16, 16), (256, 256, 16, 1)), "smem"],
        xs: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        ys: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            added = tf.add(x, y)
            subtracted = tf.sub(x, y)
            multiplied = tf.mul(x, y)
            smaller = tf.min(x, y)
            larger = tf.max(x, y)
            divided = tf.div(x, y)
            broadcast = tf.add(x, c)
            channel_broadcast = tf.add(x, channel)
            single = tf.add(xs, ys)
            return added, subtracted, multiplied, smaller, larger, divided, broadcast, channel_broadcast, single
