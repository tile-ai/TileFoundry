# RUN: evaluate %s:NegativePools %s:Reference
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 2b11c8b368adb58ed43f6979a06bad36fd5627afd2463a4eab957e37ff656958
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.unary({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=2.0{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}bias=1.0
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T1]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}count_include_pad=False{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.AVG
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}padding=(1, 1){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}ceil_mode=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.MAX
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T8]],{{\s*}}[[T9:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.pool({{\s*}}[[T0]],{{\s*}}[[T10:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kernel_size=(3, 3){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}stride=(2, 2){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}ceil_mode=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}count_include_pad=False{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=PoolKind.AVG
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T10]],{{\s*}}[[T11:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.pool_variants import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import ane


@module(entry="run", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class NegativePools:
    pools = Program

    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        negative = tf.cast(-((tf.cast(x, "i64") + 4) % 7) - 1, "f16")
        return pools(tf.reshard(negative, ((1, 32, 16, 16), (16384, 512, 32, 1)), "gmem"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        """Compute averages using the binary16 reciprocal of each window's valid count."""
        x = tf.cast(-((tf.cast(x, "i64") + 4) % 7) - 1, "f32")
        bias = tf.zeros(Tensor[(32,), "f32"])
        weights = tf.full_like(tf.zeros(Tensor[(32, 1, 3, 3), "f32"]), value=1.0)

        m = tf.max_pool2d(x, kernel_size=(2, 2), stride=(2, 2))
        shifted = (m + 1.0) * 2.0
        sums = tf.conv2d(m, weights, bias, stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=32)
        counts = tf.conv2d(tf.full_like(m, value=1.0), weights, bias, stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=32)
        inverse = tf.cast(tf.cast(1.0 / counts, "f16"), "f32")
        average = sums * inverse * 1.0000009536743164

        padded_max = tf.max_pool2d(x, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        ceiled_max = tf.max_pool2d(x, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True)
        col = tf.zeros(Tensor[(1, 32, 16, 1), "f32"])
        row = tf.zeros(Tensor[(1, 32, 1, 17), "f32"])
        padded = tf.concat((tf.concat((x, col), axis=3), row), axis=2)
        mask = tf.concat((tf.concat((tf.full_like(x, value=1.0), col), axis=3), row), axis=2)
        sums = tf.conv2d(padded, weights, bias, stride=(2, 2), padding=(0, 0), dilation=(1, 1), groups=32)
        counts = tf.conv2d(mask, weights, bias, stride=(2, 2), padding=(0, 0), dilation=(1, 1), groups=32)
        inverse = tf.cast(tf.cast(1.0 / counts, "f16"), "f32")
        ceiled_average = sums * inverse * 1.0000009536743164
        return tf.cast(tf.concat((shifted, average, padded_max, ceiled_max, ceiled_average), axis=1), "f16")
