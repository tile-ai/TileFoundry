# RUN: roundtrip %s:Program
# RUN: tilefoundry schedule candidates %s %t.json --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines
# RUN: json_facts %t.json | filecheck %s --check-prefix=ABSENT --match-full-lines

# CHECK-DAG: $.lines[0].line = "same:{{[0-9]+}}"
# CHECK-DAG: $.lines[0].candidates[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[0].candidates[0].path[0].name = "stride"
# CHECK-DAG: $.lines[0].candidates[0].path[0].value = "(1, 1)"
# CHECK-DAG: $.lines[1].line = "horizontal_step:{{[0-9]+}}"
# CHECK-DAG: $.lines[1].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[1].refused[0].reason = "{{.*}}stride{{.*}}"
# CHECK-DAG: $.lines[2].line = "strided:{{[0-9]+}}"
# CHECK-DAG: $.lines[2].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[2].refused[0].reason = "{{.*}}stride{{.*}}"
# CHECK-DAG: $.lines[3].line = "grouped:{{[0-9]+}}"
# CHECK-DAG: $.lines[3].candidates[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[3].candidates[0].path[0].name = "stride"
# CHECK-DAG: $.lines[3].candidates[0].path[0].value = "(1, 1)"
# CHECK-DAG: $.lines[3].candidates[0].path[3].name = "groups"
# CHECK-DAG: $.lines[3].candidates[0].path[3].value = "2"
# CHECK-DAG: $.lines[4].line = "single:{{[0-9]+}}"
# CHECK-DAG: $.lines[4].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[4].refused[0].reason = "{{.*}}no applicable HIR declaration{{.*}}"
# CHECK-DAG: $.lines[5].line = "dilated:{{[0-9]+}}"
# CHECK-DAG: $.lines[5].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[5].refused[0].reason = "{{.*}}dilation{{.*}}"
# CHECK-DAG: $.lines[6].line = "wide_step:{{[0-9]+}}"
# CHECK-DAG: $.lines[6].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[6].refused[0].reason = "{{.*}}stride{{.*}}"
# CHECK-DAG: $.lines[7].line = "wide_pad:{{[0-9]+}}"
# CHECK-DAG: $.lines[7].refused[0].id = "T.ane.conv"
# CHECK-DAG: $.lines[7].refused[0].reason = "{{.*}}padding{{.*}}"
# CHECK-DAG: $.target = "apple.m2_pro.ane"
# ABSENT-NOT: $.lines[1].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[2].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[4].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[5].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[6].candidates[{{[0-9]+}}].id = "T.ane.conv"
# ABSENT-NOT: $.lines[7].candidates[{{[0-9]+}}].id = "T.ane.conv"

"""Convolutions offered to ANE: one NE task takes an fp16 convolution of a 3x3 kernel.

ANE refuses fp32 operands, dilation, non-unit stride and padding at or beyond the kernel.
"""
from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="hir_conv", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Program:
    @func
    def hir_conv(
        x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        w: Tensor[(32, 32, 3, 3), "f16", ((32, 32, 3, 3), (288, 9, 3, 1)), "gmem"],
        b: Tensor[(32,), "f16", ((32,), (1,)), "gmem"],
        xs: Tensor[(1, 32, 16, 16), "f32", ((1, 32, 16, 16), (8192, 256, 16, 1)), "smem"],
        ws: Tensor[(32, 32, 3, 3), "f32", ((32, 32, 3, 3), (288, 9, 3, 1)), "gmem"],
        bs: Tensor[(32,), "f32", ((32,), (1,)), "gmem"],
        wg: Tensor[(32, 16, 3, 3), "f16", ((32, 16, 3, 3), (144, 9, 3, 1)), "gmem"],
    ):
        with Mesh(("engine",), layout=(1,), names=("engine",)) as _engine:
            same = tf.conv2d(x, w, b, stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1)
            horizontal_step = tf.conv2d(x, w, b, stride=(1, 2), padding=(0, 0), dilation=(1, 1), groups=1)
            strided = tf.conv2d(x, w, b, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=1)
            grouped = tf.conv2d(x, wg, b, stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=2)
            single = tf.conv2d(xs, ws, bs, stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1)
            dilated = tf.conv2d(x, w, b, stride=(1, 1), padding=(2, 2), dilation=(2, 2), groups=1)
            wide_step = tf.conv2d(x, w, b, stride=(3, 3), padding=(1, 1), dilation=(1, 1), groups=1)
            wide_pad = tf.conv2d(x, w, b, stride=(1, 1), padding=(3, 3), dilation=(1, 1), groups=1)
            return same, horizontal_step, strided, grouped, single, dilated, wide_step, wide_pad
