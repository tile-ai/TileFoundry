# RUN: roundtrip %s:Bf16MatchesTorchTanhValue
# RUN: evaluate %s:Bf16MatchesTorchTanhValue %s:Bf16MatchesTorchTanhValueReference --rtol 0 --atol 0
# RUN: evaluate %s:F32MatchesTorchTanhValue %s:F32MatchesTorchTanhValueReference --rtol 0 --atol 0

# RUN: tilefoundry analyze %s:PartialMaxPasses | filecheck %s --check-prefix=TYPE0
# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR1


# TYPE0: result =
# TYPE0: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("max"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE0-NEXT: return result
# ERROR1: {{^}}VerifyError: {{.*}}{{Tanh}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialMaxPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.tanh(x0)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.tanh(x0)
        return result


@module(entry='run', target=cpu.Target())
class Bf16MatchesTorchTanhValue:

    @func
    def run(x0: Tensor[(10,), 'bf16']):
        sample = tf.cast(tf.cast(x0, 'f32') * 0.37, 'bf16')
        v0 = tf.tanh(sample)
        return v0


@module(entry='run', target=cpu.Target())
class Bf16MatchesTorchTanhValueReference:

    @func
    def run(x0: Tensor[(10,), 'bf16']):
        sample = tf.cast(tf.cast(x0, 'f32') * 0.37, 'bf16')
        x = tf.cast(sample, dtype='f64')
        two = tf.cast(2.0, dtype='f64')
        one = tf.cast(1.0, dtype='f64')
        exponential = tf.exp(two * x)
        return tf.cast((exponential - one) / (exponential + one), dtype='bf16')


@module(entry='run', target=cpu.Target())
class F32MatchesTorchTanhValue:

    @func
    def run(x0: Tensor[(10,), 'f32']):
        sample = x0 * 0.37
        v0 = tf.tanh(sample)
        return v0


@module(entry='run', target=cpu.Target())
class F32MatchesTorchTanhValueReference:

    @func
    def run(x0: Tensor[(10,), 'f32']):
        sample = x0 * 0.37
        x = tf.cast(sample, dtype='f64')
        two = tf.cast(2.0, dtype='f64')
        one = tf.cast(1.0, dtype='f64')
        exponential = tf.exp(two * x)
        return tf.cast((exponential - one) / (exponential + one), dtype='f32')
