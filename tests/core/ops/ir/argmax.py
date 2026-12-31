# RUN: roundtrip %s:TestArgmaxLayoutKeepsSurvivingSplit0
# RUN: tilefoundry analyze %s:TestArgmaxLayoutKeepsSurvivingSplit0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestArgmaxLayoutKeepsSurvivingSplit1 | filecheck %s --check-prefix=LAYOUT1

# LAYOUT0: result =
# LAYOUT0: # {{Tensor\[\(4,\), "[^"\n]+"\]}}{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[{{.*}}, ShardLayout( layout=Layout((4,{{(?: 1(?:, 1)*,?)?}}), {{.*}}), attrs=(S(0),), mesh={{.*}})]{{$}}
# LAYOUT1-NEXT: return result

# RUN: evaluate %s:GreedySamplingValue %s:GreedySamplingValueReference --rtol 0 --atol 0

# RUN: not as_script %s:AxisOutOfRange 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: tilefoundry analyze %s:DefaultAxisLast | filecheck %s --check-prefix=TYPE1
# RUN: not as_script %s:NestedModesFallBackToFlatAxisProjection 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:PartialInputRejected 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:ReductionAxisSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR4


# ERROR0: {{^}}VerifyError: {{.*}}{{out of range}}
# TYPE1: result =
# TYPE1: # Tensor[(1,), "i64"]{{$}}
# TYPE1-NEXT: return result
# ERROR2: {{^}}VerifyError: {{.*}}{{reduction axis 1.*Split-sharded.*Reshard}}
# ERROR3: {{^}}VerifyError: {{.*}}{{x carries Partial}}
# ERROR4: {{^}}VerifyError: {{.*}}{{reduction axis 1.*Split-sharded.*Reshard}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AxisOutOfRange:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        result = tf.argmax(x0, axis=3)
        return result


@module(entry='run', target=cpu.Target())
class DefaultAxisLast:

    @func
    def run(x0: Tensor[(1, 151936), 'f32']):
        result = tf.argmax(x0)
        return result


@module(entry='run', target=cpu.Target())
class NestedModesFallBackToFlatAxisProjection:
    thread = Mesh((Topology('thread', 8),), layout=(8,), names=('lane',))

    @func
    def run(x0: Tensor[(8, 512), 'f32', ShardLayout(layout=Layout(((8, 8), (4, 16)), ((512, 64), (16, 1))), attrs=(S(1),), mesh=thread), 'rmem']):
        result = tf.argmax(x0, axis=1)
        return result


@module(entry='run', target=cpu.Target())
class PartialInputRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4, 256) @ {gpu.g @ P('max')}]):
        result = tf.argmax(x0)
        return result


@module(entry='run', target=cpu.Target())
class ReductionAxisSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4, 4 @ gpu.g, 64)]):
        result = tf.argmax(x0)
        return result


@module(entry='run', target=cpu.Target())
class GreedySamplingValue:
    """The position term breaks ties while preserving the order of distinct logits."""

    @func
    def run(x0: Tensor[(1, 151936), 'f32']):
        indices = tf.arange(Tensor[(151936,), "i64"])
        scores = x0 + tf.cast(indices, "f32") * 0.000001
        return tf.argmax(scores)


@module(entry='run', target=cpu.Target())
class GreedySamplingValueReference:

    @func
    def run(x0: Tensor[(1, 151936), 'f32']):
        indices = tf.arange(Tensor[(151936,), "i64"])
        scores = x0 + tf.cast(indices, "f32") * 0.000001
        maximum = tf.reduce(scores, axes=(-1,), keepdim=True, kind=ReduceKind.MAX)
        absent = tf.full_like(indices, value=151936)
        candidates = tf.where(scores == maximum, indices, absent)
        return tf.reduce(candidates, axes=(-1,), keepdim=False, kind=ReduceKind.MIN)


@module(entry='run', target=cpu.Target())
class TestArgmaxLayoutKeepsSurvivingSplit0:

    @func
    def run(x0: Tensor[(4, 256), 'f32']):
        result = tf.argmax(x0)
        return result


@module(entry='run', target=cpu.Target())
class TestArgmaxLayoutKeepsSurvivingSplit1:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 256), 'f32', (4 @ gpu.g, 256)]):
        result = tf.argmax(x0)
        return result
