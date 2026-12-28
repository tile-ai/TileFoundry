# RUN: evaluate %s:Centered %s:Reference --rtol 0.00390625 --atol 0.00390625
# RUN: tilefoundry schedule finalize %s:Program %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: 2af7668d31309ca48b1b799b0d480752c2d4e03cdfff6ad0951741a500e3fef5
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T1]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(3,){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.00078125{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}to_width=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T0]],{{\s*}}[[T2]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.SUB
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.bypass({{\s*}}[[T3]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}perm=(2, 1, 0)
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.reduce({{\s*}}[[T4]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}axes=(3,){{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}keepdim=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=ReduceKind.SUM{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}square=True{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}scale=0.00078125{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}post=T.ane.Post.RSQRT{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}epsilon=1e-05{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}to_width=True
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T3]],{{\s*}}[[T5]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.MUL
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T6]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.layer_norm_wide import Program as Program
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import ane


@module(entry="input", target=cpu.Target())
class Samples:
    @func
    def input():
        count_by_token = tf.stack((15, 20, 25, 40, 60, 70, 80, 105, 130, 160, 225, 320, 445, 510), axis=0)
        tokens = tf.arange(Tensor[(64,), "i64"])
        channels = tf.reshape(tf.arange(Tensor[(1280,), "i64"]), (1280, 1))
        counts = tf.index_select(count_by_token, tokens % 14, dim=0)
        position = (channels - tokens + 1280) % 1280
        deviation = tf.where(position < counts, 1, tf.where(position < 2 * counts, -1, 0))
        data = tf.cast(deviation + (tokens % 3 - 1), "f16")
        return tf.reshard(tf.reshape(data, (1, 1280, 1, 64)), (1, 1280, 1, 64), "gmem")

@module(entry="run", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Centered:
    norm = Program
    samples = Samples

    @func
    def run():
        return norm(samples())


@module(entry="run", target=cpu.Target())
class Reference:
    samples = Samples

    @func
    def run():
        x = tf.cast(samples(), "f32")
        mean = tf.reduce(x, axes=(1,), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1,), keepdim=True, kind=ReduceKind.MEAN)
        return tf.cast(centered * tf.rsqrt(variance + 1e-5), "f16")
