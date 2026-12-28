# RUN: evaluate %s:Scaled %s:Reference --atol 0.5
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT

# CASE0_IMAGE: 5f2cb97e4d1e39e58257ea6dfe577b17b04afa509ea4908eb759da76b95e4944
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"

from tests.apple.ane.schedule.Inputs.ffn import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import ane


@module(entry="run", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Scaled:
    inner = Program

    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16", ((1, 32, 16, 16), (16384, 512, 32, 1)), "gmem"]):
        return inner(tf.reshard(x * tf.cast(0.03125, "f16"), ((1, 32, 16, 16), (16384, 512, 32, 1)), "gmem"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        x: Tensor[(1, 32, 16, 16), "f16"],
        gate: Tensor[(32, 32, 1, 1), "f16"],
        up: Tensor[(32, 32, 1, 1), "f16"],
        down: Tensor[(32, 32, 1, 1), "f16"],
    ):
        x = tf.cast(x, "f32") * 0.03125
        b = tf.zeros(Tensor[(32,), "f32"])
        g = tf.conv2d(x, tf.cast(gate, "f32"), b, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        u = tf.conv2d(x, tf.cast(up, "f32"), b, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        a = tf.cast(tf.cast(tf.silu(g), "f16"), "f32")
        h = tf.cast(tf.cast(a * u * 1.0000009536743164, "f16"), "f32")
        y = tf.conv2d(h, tf.cast(down, "f32"), b, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return tf.cast(y * 1.0000009536743164, "f16")
