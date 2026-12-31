# RUN: roundtrip %s:TestLayerNormPreservesPrefixSplit0
# RUN: tilefoundry analyze %s:TestLayerNormPreservesPrefixSplit0 | filecheck %s --check-prefix=LAYOUT0

# LAYOUT0: result =
# LAYOUT0: # Tensor[{{.*}}, ShardLayout( layout=Layout((4, 2, 3, 4), {{.*}}), attrs=(S(0),), mesh={{.*}})]{{$}}
# LAYOUT0-NEXT: return result

# RUN: evaluate %s:Bf16F32AffineValue %s:Bf16F32AffineValueReference --rtol 0.01 --atol 0.01
# RUN: evaluate %s:CommonF16Value %s:CommonF16ValueReference --rtol 0.001 --atol 0.001
# RUN: evaluate %s:CommonF32Value %s:CommonF32ValueReference --rtol 1e-05 --atol 1e-05
# RUN: evaluate %s:F16F32AffineValue %s:F16F32AffineValueReference --rtol 0.001 --atol 0.001

# RUN: not as_script %s:AffineDtypesMustMatch 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:AxisOutOfRange 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:BiasBroadcastShapeRejected 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:F32InputRejectsF16Affine 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:NormalizedBiasSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: not as_script %s:NormalizedWeightSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR5
# RUN: not as_script %s:NormalizedXSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR6
# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR7
# RUN: not as_script %s:PartialWeightErrors 2>&1 | filecheck %s --check-prefix=ERROR8
# RUN: tilefoundry analyze %s:Passthrough | filecheck %s --check-prefix=TYPE9
# RUN: not as_script %s:WeightBroadcastShapeRejected 2>&1 | filecheck %s --check-prefix=ERROR10


# ERROR0: {{^}}VerifyError: {{.*}}{{weight dtype.*bias dtype}}
# ERROR1: {{^}}VerifyError: {{.*}}{{axis 2 out of range for rank 2}}
# ERROR2: {{^}}VerifyError: {{.*}}{{bias shape \(1, 4\).*x\.shape\[1:\].*\(3, 4\)}}
# ERROR3: {{^}}VerifyError: {{.*}}{{affine dtype.*must match x dtype}}
# ERROR4: {{^}}VerifyError: {{.*}}{{bias normalized axis 0.*Split-sharded.*Reshard}}
# ERROR5: {{^}}VerifyError: {{.*}}{{weight normalized axis 0.*Split-sharded.*Reshard}}
# ERROR6: {{^}}VerifyError: {{.*}}{{x normalized axis 1.*Split-sharded.*Reshard}}
# ERROR7: {{^}}VerifyError: {{.*}}{{LayerNorm}}
# ERROR8: {{^}}VerifyError: {{.*}}{{weight.*Partial.*mesh axis 0}}
# TYPE9: result =
# TYPE9: # Tensor[(4, 8), "f32"]{{$}}
# TYPE9-NEXT: return result
# ERROR10: {{^}}VerifyError: {{.*}}{{weight shape \(1, 4\).*x\.shape\[1:\].*\(3, 4\)}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AffineDtypesMustMatch:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f16'], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class AxisOutOfRange:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32'], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=2, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class BiasBroadcastShapeRejected:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f32'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(1, 4), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-2, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class F32InputRejectsF16Affine:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f16'], x2: Tensor[(8,), 'f16']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class NormalizedBiasSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32'], x2: Tensor[(8,), 'f32', (4 @ gpu.g, 2)]):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class NormalizedWeightSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32', (4 @ gpu.g, 2)], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class NormalizedXSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 4), 'f32', (8, 4 @ gpu.g)], x1: Tensor[(4,), 'f32'], x2: Tensor[(4,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(8,), 'f32'], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class PartialWeightErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32', (8,) @ {gpu.g @ P('sum')}], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class Passthrough:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32'], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class WeightBroadcastShapeRejected:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f32'], x1: Tensor[(1, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return result


@module(entry='run', target=cpu.Target())
class Bf16F32AffineValue:

    @func
    def run(x0: Tensor[(2, 3, 4), 'bf16'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        v0 = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return v0


@module(entry='run', target=cpu.Target())
class Bf16F32AffineValueReference:

    @func
    def run(x0: Tensor[(2, 3, 4), 'bf16'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        x = tf.cast(x0, dtype='f32')
        mean = tf.reduce(x, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        normalized = centered * tf.rsqrt(variance + 1e-05)
        affine = normalized * tf.cast(x1, dtype='f32') + tf.cast(x2, dtype='f32')
        return tf.cast(affine, dtype='bf16')


@module(entry='run', target=cpu.Target())
class CommonF16Value:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f16'], x1: Tensor[(3, 4), 'f16'], x2: Tensor[(3, 4), 'f16']):
        v0 = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return v0


@module(entry='run', target=cpu.Target())
class CommonF16ValueReference:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f16'], x1: Tensor[(3, 4), 'f16'], x2: Tensor[(3, 4), 'f16']):
        x = tf.cast(x0, dtype='f32')
        mean = tf.reduce(x, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        normalized = centered * tf.rsqrt(variance + 1e-05)
        affine = normalized * tf.cast(x1, dtype='f32') + tf.cast(x2, dtype='f32')
        return tf.cast(affine, dtype='f16')


@module(entry='run', target=cpu.Target())
class CommonF32Value:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f32'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        v0 = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return v0


@module(entry='run', target=cpu.Target())
class CommonF32ValueReference:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f32'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        x = tf.cast(x0, dtype='f32')
        mean = tf.reduce(x, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        normalized = centered * tf.rsqrt(variance + 1e-05)
        affine = normalized * tf.cast(x1, dtype='f32') + tf.cast(x2, dtype='f32')
        return tf.cast(affine, dtype='f32')


@module(entry='run', target=cpu.Target())
class F16F32AffineValue:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f16'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        v0 = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return v0


@module(entry='run', target=cpu.Target())
class F16F32AffineValueReference:

    @func
    def run(x0: Tensor[(2, 3, 4), 'f16'], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        x = tf.cast(x0, dtype='f32')
        mean = tf.reduce(x, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        centered = x - mean
        variance = tf.reduce(centered * centered, axes=(1, 2), keepdim=True, kind=ReduceKind.MEAN)
        normalized = centered * tf.rsqrt(variance + 1e-05)
        affine = normalized * tf.cast(x1, dtype='f32') + tf.cast(x2, dtype='f32')
        return tf.cast(affine, dtype='f16')


@module(entry='run', target=cpu.Target())
class TestLayerNormPreservesPrefixSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 3, 4), 'f32', (4 @ gpu.g, 2, 3, 4)], x1: Tensor[(3, 4), 'f32'], x2: Tensor[(3, 4), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=1, eps=1e-05)
        return result
