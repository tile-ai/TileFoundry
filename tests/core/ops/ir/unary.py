# RUN: roundtrip %s:RoundTies
# RUN: evaluate %s:RoundTies %s:RoundTiesReference --rtol 1e-5 --atol 1e-5
# RUN: evaluate %s:AbsF32Value %s:AbsF32ValueReference --rtol 1e-05 --atol 1e-05
# RUN: evaluate %s:ExpBf16Value %s:ExpBf16ValueReference --rtol 1e-05 --atol 1e-05
# RUN: evaluate %s:ExpF16Value %s:ExpF16ValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:AbsPartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: tilefoundry analyze %s:ExpPartialMaxPasses | filecheck %s --check-prefix=TYPE1
# RUN: not as_script %s:ExpPartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: tilefoundry analyze %s:LowPrecisionPassthroughFp8e4m3 | filecheck %s --check-prefix=TYPE3
# RUN: not as_script %s:NegPartialMaxErrors 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: tilefoundry analyze %s:NegPartialSumPasses | filecheck %s --check-prefix=TYPE5
# RUN: not as_script %s:RsqrtPartialMaxErrors 2>&1 | filecheck %s --check-prefix=ERROR6


# ERROR0: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE1: result =
# TYPE1: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("max"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE1-NEXT: return result
# ERROR2: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE3: result =
# TYPE3: # Tensor[(4, 8), "fp8e4m3"]{{$}}
# TYPE3-NEXT: return result
# ERROR4: {{^}}VerifyError: {{.*}}{{carries Partial}}
# TYPE5: result =
# TYPE5: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE5-NEXT: return result
# ERROR6: {{^}}VerifyError: {{.*}}{{carries Partial}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AbsPartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.abs(x0)
        return result


@module(entry='run', target=cpu.Target())
class ExpPartialMaxPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.exp(x0)
        return result


@module(entry='run', target=cpu.Target())
class ExpPartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.exp(x0)
        return result


@module(entry='run', target=cpu.Target())
class LowPrecisionPassthroughFp8e4m3:

    @func
    def run(x0: Tensor[(4, 8), 'fp8e4m3']):
        result = tf.neg(x0)
        return result


@module(entry='run', target=cpu.Target())
class NegPartialMaxErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.neg(x0)
        return result


@module(entry='run', target=cpu.Target())
class NegPartialSumPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.neg(x0)
        return result


@module(entry='run', target=cpu.Target())
class RsqrtPartialMaxErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.rsqrt(x0)
        return result






@module(entry='run', target=cpu.Target())
class AbsF32Value:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        v0 = tf.abs(x0)
        return v0


@module(entry='run', target=cpu.Target())
class AbsF32ValueReference:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        return tf.where(x0 < 0.0, -x0, x0)


@module(entry='run', target=cpu.Target())
class ExpBf16Value:

    @func
    def run(x0: Tensor[(4,), 'bf16']):
        v0 = tf.exp(x0)
        return v0


@module(entry='run', target=cpu.Target())
class ExpBf16ValueReference:

    @func
    def run(x0: Tensor[(4,), 'bf16']):
        x = tf.cast(x0, dtype='f32')
        return tf.cast(tf.exp2(x * 1.4426950408889634), dtype='bf16')


@module(entry='run', target=cpu.Target())
class ExpF16Value:

    @func
    def run(x0: Tensor[(4,), 'f16']):
        v0 = tf.exp(x0)
        return v0


@module(entry='run', target=cpu.Target())
class ExpF16ValueReference:

    @func
    def run(x0: Tensor[(4,), 'f16']):
        x = tf.cast(x0, dtype='f32')
        return tf.cast(tf.exp2(x * 1.4426950408889634), dtype='f16')


@module(entry="run", target=cpu.Target())
class RoundTies:
    @func
    def run():
        scalar = tf.zeros(Tensor[(), "f32"])
        source = tf.stack((
            tf.full_like(scalar, value=-2.5),
            tf.full_like(scalar, value=-1.5),
            tf.full_like(scalar, value=-0.5),
            tf.full_like(scalar, value=0.5),
            tf.full_like(scalar, value=1.5),
            tf.full_like(scalar, value=2.5),
        ), axis=0)
        return tf.round(source)


@module(entry="run", target=cpu.Target())
class RoundTiesReference:
    @func
    def run():
        scalar = tf.zeros(Tensor[(), "f32"])
        return tf.stack((
            tf.full_like(scalar, value=-2.0),
            tf.full_like(scalar, value=-2.0),
            scalar,
            scalar,
            tf.full_like(scalar, value=2.0),
            tf.full_like(scalar, value=2.0),
        ), axis=0)
