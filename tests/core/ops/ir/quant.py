# RUN: roundtrip %s:SignedQuant
# RUN: evaluate %s:SignedQuant %s:SignedReference
# RUN: evaluate %s:ZeroQuant %s:ZeroReference
# RUN: tilefoundry analyze %s:SymbolicQuant --dim quant_symbolic_last=12 | filecheck %s --check-prefix=SYMBOLIC
# RUN: evaluate %s:SymbolicReference %s:SymbolicQuant
# RUN: not evaluate %s:IndivisibleRuntimeShape %s:SymbolicQuant 2>&1 | filecheck %s --check-prefix=RUNTIME

# SYMBOLIC: result = tf.quant({{.*}})  # Tuple[Tensor[(2, 12), "fp8e4m3"], Tensor[(2, 3), "f32"]]{{$}}
# RUNTIME: {{^}}EvalError: {{.*}}Quant: runtime last dim 10 not divisible by group=4

# RUN: tilefoundry analyze %s:TestQuantLayoutsDescribeResults0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestQuantPropagatesRepresentableShardingOuterAxis0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestQuantPropagatesRepresentableShardingWholeGroupLastAxis0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestQuantAcceptsFactorizedGroups0 | filecheck %s --check-prefix=LAYOUT3
# RUN: tilefoundry analyze %s:TestQuantPreservesVaryingOwnership0 | filecheck %s --check-prefix=LAYOUT4

# LAYOUT0: result =
# LAYOUT0: # Tuple[Tensor[(2, 256), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(2, 2), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tuple[Tensor[(4, 256), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 256), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}], Tensor[(4, 2), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 2), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tuple[Tensor[(2, 1024), "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 4, 256), {{.*}}), attrs=(S(1),), mesh={{.*?}}){{(?:, "[^"]+")?}}], Tensor[(2, 8), "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 4, 2), {{.*}}), attrs=(S(1),), mesh={{.*?}}){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tuple[Tensor[{{.*?}}, "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 4, 256), {{.*}}), attrs=(S(1),), mesh={{.*?}}){{(?:, "[^"]+")?}}], Tensor[(2, 8), "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 4, 2), {{.*}}), attrs=(S(1),), mesh={{.*?}}){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT3-NEXT: return result
# LAYOUT4: result =
# LAYOUT4: # Tuple[Tensor[(2, 256), "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 256), (256, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}], Tensor[(2, 2), "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 2), (2, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT4-NEXT: return result

# RUN: not as_script %s:BooleanGroup 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:IndivisibleLastDim 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:LastSplitThroughGroupRejected 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:NegativeGroup 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:OverlappingLastSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: not as_script %s:PartialInputRejected 2>&1 | filecheck %s --check-prefix=ERROR5
# RUN: tilefoundry analyze %s:Rank2PerTokenGroup128 | filecheck %s --check-prefix=TYPE6
# RUN: not as_script %s:RankZeroRejected 2>&1 | filecheck %s --check-prefix=ERROR7
# RUN: not as_script %s:StridedLastSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR8
# RUN: not as_script %s:UnknownScheme 2>&1 | filecheck %s --check-prefix=ERROR9
# RUN: not as_script %s:UnsupportedTargetDtype 2>&1 | filecheck %s --check-prefix=ERROR10
# RUN: not as_script %s:ZeroGroup 2>&1 | filecheck %s --check-prefix=ERROR11


# ERROR0: {{^}}VerifyError: {{.*}}{{positive non-boolean integer.*True}}
# ERROR1: {{^}}VerifyError: {{.*}}{{not divisible by group}}
# ERROR2: {{^}}VerifyError: {{.*}}{{last axis 1 Split cuts through group=128.*Reshard}}
# ERROR3: {{^}}VerifyError: {{.*}}{{positive non-boolean integer.*-4}}
# ERROR4: {{^}}VerifyError: {{.*}}{{last axis 1 Split cuts through group=128.*Reshard}}
# ERROR5: {{^}}VerifyError: {{.*}}{{x carries Partial}}
# TYPE6: result =
# TYPE6: # Tuple[Tensor[(1, 2048), "fp8e4m3"], Tensor[(1, 16), "f32"]]{{$}}
# TYPE6-NEXT: return result
# ERROR7: {{^}}VerifyError: {{.*}}{{at least rank-1}}
# ERROR8: {{^}}VerifyError: {{.*}}{{last axis 1 Split cuts through group=128.*Reshard}}
# ERROR9: {{^}}VerifyError: {{.*}}{{scheme must be 'per_token_group'.*block}}
# ERROR10: {{^}}VerifyError: {{.*}}{{target_dtype must be fp8e4m3.*f8e8m0}}
# ERROR11: {{^}}VerifyError: {{.*}}{{positive non-boolean integer.*0}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class BooleanGroup:

    @func
    def run(x0: Tensor[(1, 128), 'bf16']):
        result = tf.quant(x0, group=True)
        return result


@module(entry='run', target=cpu.Target())
class IndivisibleLastDim:

    @func
    def run(x0: Tensor[(1, 100), 'bf16']):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class LastSplitThroughGroupRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 256), 'f32', (2, 4 @ gpu.g, 64)]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class NegativeGroup:

    @func
    def run(x0: Tensor[(1, 128), 'bf16']):
        result = tf.quant(x0, group=-4)
        return result


@module(entry='run', target=cpu.Target())
class OverlappingLastSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 1024), 'f32', ((2, 4 @ gpu.g, 256), (1024, 128, 1))]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class PartialInputRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 2048), 'f32', (1, 2048) @ {gpu.g @ P('max')}]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class Rank2PerTokenGroup128:

    @func
    def run(x0: Tensor[(1, 2048), 'bf16']):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class RankZeroRejected:

    @func
    def run(x0: Tensor[(), 'bf16']):
        result = tf.quant(x0, group=1)
        return result


@module(entry='run', target=cpu.Target())
class StridedLastSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 1024), 'f32', ((2, 4 @ gpu.g, 256), (1024, 256, 2))]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class UnknownScheme:

    @func
    def run(x0: Tensor[(1, 128), 'bf16']):
        result = tf.quant(x0, scheme='block')
        return result


@module(entry='run', target=cpu.Target())
class UnsupportedTargetDtype:

    @func
    def run(x0: Tensor[(1, 128), 'bf16']):
        result = tf.quant(x0, target_dtype='f8e8m0')
        return result


@module(entry='run', target=cpu.Target())
class ZeroGroup:

    @func
    def run(x0: Tensor[(1, 128), 'bf16']):
        result = tf.quant(x0, group=0)
        return result


@module(entry='run', target=cpu.Target())
class TestQuantLayoutsDescribeResults0:

    @func
    def run(x0: Tensor[(2, 256), 'bf16']):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class TestQuantPropagatesRepresentableShardingOuterAxis0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'bf16', (4 @ gpu.g, 256)]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class TestQuantPropagatesRepresentableShardingWholeGroupLastAxis0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 1024), 'bf16', (2, 4 @ gpu.g, 256)]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class TestQuantAcceptsFactorizedGroups0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 1024), 'bf16', ShardLayout(layout=Layout((2, 256, 4), (1024, 4, 1)), attrs=(S(1),), mesh=gpu)]):
        result = tf.quant(x0)
        return result


@module(entry='run', target=cpu.Target())
class TestQuantPreservesVaryingOwnership0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 256), 'bf16', (2, 256) @ {gpu.g @ V()}]):
        result = tf.quant(x0)
        return result


@module(entry="inputs", target=cpu.Target())
class SignedInput:
    @func
    def inputs():
        item = tf.zeros(Tensor[(1, 1), "f32"])
        return tf.concat((
            tf.full_like(item, value=224.0),
            tf.full_like(item, value=-112.0),
            tf.full_like(item, value=7.0),
            tf.full_like(item, value=-1.0),
            tf.full_like(item, value=3.0),
            tf.full_like(item, value=-12.0),
            tf.full_like(item, value=96.0),
            tf.full_like(item, value=-48.0),
        ), axis=1)


@module(entry="run", target=cpu.Target())
class SignedQuant:
    sample = SignedInput

    @func
    def run():
        return tf.quant(sample(), group=4)


@module(entry="run", target=cpu.Target())
class SignedReference:
    sample = SignedInput

    @func
    def run():
        x = sample()
        groups = tf.reshape(x, new_shape=(1, 2, 4))
        peaks = tf.reduce(tf.abs(groups), axes=(2,), keepdim=False, kind=ReduceKind.MAX)
        scale = peaks / 448.0
        normalized = groups / tf.reshape(scale, new_shape=(1, 2, 1))
        quantized = tf.cast(tf.clamp(normalized, min_val=-448.0, max_val=448.0), "fp8e4m3")
        return tf.reshape(quantized, new_shape=(1, 8)), scale


@module(entry="run", target=cpu.Target())
class ZeroQuant:
    @func
    def run():
        return tf.quant(tf.zeros(Tensor[(2, 8), "f32"]), group=4)


@module(entry="run", target=cpu.Target())
class ZeroReference:
    @func
    def run():
        values = tf.cast(tf.zeros(Tensor[(2, 8), "f32"]), "fp8e4m3")
        scale = tf.zeros(Tensor[(2, 2), "f32"]) + 1.0
        return values, scale


_QUANT_LAST = DimVar("quant_symbolic_last", 1, 1024)


@module(entry="run", target=cpu.Target())
class SymbolicQuant:
    @func
    def run(x: Tensor[(2, _QUANT_LAST), "f32"]):
        result = tf.quant(x, group=4)
        return result


@module(entry="run", target=cpu.Target())
class SymbolicReference:
    @func
    def run(x: Tensor[(2, 12), "f32"]):
        groups = tf.reshape(x, new_shape=(2, 3, 4))
        peaks = tf.reduce(tf.abs(groups), axes=(2,), keepdim=False, kind=ReduceKind.MAX)
        scale = tf.where(peaks == 0.0, tf.full_like(peaks, value=1.0), peaks / 448.0)
        normalized = groups / tf.reshape(scale, new_shape=(2, 3, 1))
        quantized = tf.cast(tf.clamp(normalized, min_val=-448.0, max_val=448.0), "fp8e4m3")
        return tf.reshape(quantized, new_shape=(2, 12)), scale


@module(entry="run", target=cpu.Target())
class IndivisibleRuntimeShape:
    @func
    def run(x: Tensor[(2, 10), "f32"]):
        return x
