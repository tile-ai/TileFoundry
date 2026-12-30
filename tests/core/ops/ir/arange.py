# RUN: roundtrip %s:HalfOpenValue
# RUN: tilefoundry analyze %s:HalfOpenValue | filecheck %s --check-prefix=TYPE
# RUN: not as_script %s:RankZero 2>&1 | filecheck %s --check-prefix=RANK
# RUN: not as_script %s:ZeroStep 2>&1 | filecheck %s --check-prefix=STEP
# RUN: not as_script %s:FloatDtype 2>&1 | filecheck %s --check-prefix=DTYPE

# TYPE: tf.arange({{.*}})  # Tensor[(3,), "i64"]{{$}}
# RANK: {{^}}VerifyError: {{.*}}type must have rank 1
# STEP: {{^}}VerifyError: {{.*}}step must be a positive static integer
# DTYPE: {{^}}VerifyError: {{.*}}dtype must be i32 or i64

# RUN: evaluate %s:HalfOpenValue %s:HalfOpenValueReference --rtol 0 --atol 0





from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class HalfOpenValue:

    @func
    def run():
        v0 = tf.arange(type=Tensor[(3,), 'i64'], start=2, step=2)
        return v0


@module(entry='run', target=cpu.Target())
class HalfOpenValueReference:

    @func
    def run():
        return tf.cast(tf.stack((2, 4, 6), axis=0), dtype='i64')


@module(entry="run", target=cpu.Target())
class RankZero:
    @func
    def run():
        return tf.arange(Tensor[(), "i64"])


@module(entry="run", target=cpu.Target())
class ZeroStep:
    @func
    def run():
        return tf.arange(Tensor[(8,), "i64"], step=0)


@module(entry="run", target=cpu.Target())
class FloatDtype:
    @func
    def run():
        return tf.arange(Tensor[(8,), "f32"])
