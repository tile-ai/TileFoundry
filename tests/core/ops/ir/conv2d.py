# RUN: roundtrip %s:TestConv2dLayoutDescribesResult0
# RUN: tilefoundry analyze %s:TestConv2dLayoutDescribesResult0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestConv2dRelationPropagatesSurvivingSplitsInputBatchSplit0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestConv2dRelationPropagatesSurvivingSplitsWeightAndBiasOutputChannelSplit0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestConv2dAcceptsContractionPartial0 | filecheck %s --check-prefix=LAYOUT3

# LAYOUT0: result =
# LAYOUT0: # Tensor[(2, 6, 4, 5), "{{[^"\n]+}}"]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[{{.*}}layout=Layout((2, {{(?:1, )?}}6, 4, 5), {{.*}}), attrs=(S(0),),{{.*}}]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[{{.*}}layout=Layout((2, 2, 3, 4, 5), {{.*}}), attrs=(S(1),),{{.*}}]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[{{.*}}layout=Layout((1, 4, 6, 6), {{.*}}), attrs=(P("sum"),),{{.*}}]{{$}}
# LAYOUT3-NEXT: return result

# RUN: evaluate %s:GroupedValue %s:GroupedValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:BiasDtype 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:BiasExtent 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:BiasRank 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:ContractionRequiresPartialBias 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: not as_script %s:DilationLength 2>&1 | filecheck %s --check-prefix=ERROR5
# RUN: not as_script %s:DilationPositive 2>&1 | filecheck %s --check-prefix=ERROR6
# RUN: not as_script %s:GroupedInputChannelRelationIsUnderivable 2>&1 | filecheck %s --check-prefix=ERROR9
# RUN: not as_script %s:GroupsPositive 2>&1 | filecheck %s --check-prefix=ERROR10
# RUN: not as_script %s:InputChannelSplitRequiresWeightPeer 2>&1 | filecheck %s --check-prefix=ERROR11
# RUN: not as_script %s:InputChannelsDivisible 2>&1 | filecheck %s --check-prefix=ERROR12
# RUN: not as_script %s:OutputChannelsDivisible 2>&1 | filecheck %s --check-prefix=ERROR13
# RUN: not as_script %s:PaddingLength 2>&1 | filecheck %s --check-prefix=ERROR14
# RUN: not as_script %s:PaddingNonNegative 2>&1 | filecheck %s --check-prefix=ERROR15
# RUN: not as_script %s:Rank4Input 2>&1 | filecheck %s --check-prefix=ERROR16
# RUN: not as_script %s:SpatialHaloIsUnderivable 2>&1 | filecheck %s --check-prefix=ERROR17
# RUN: not as_script %s:StrideLength 2>&1 | filecheck %s --check-prefix=ERROR18
# RUN: not as_script %s:StridePositive 2>&1 | filecheck %s --check-prefix=ERROR19
# RUN: not as_script %s:TranslatedSpatialSplitIsUnderivable 2>&1 | filecheck %s --check-prefix=ERROR20
# RUN: not as_script %s:WeightDtype 2>&1 | filecheck %s --check-prefix=ERROR21
# RUN: not as_script %s:WeightInputChannels 2>&1 | filecheck %s --check-prefix=ERROR22


# ERROR1: {{^}}VerifyError: {{.*}}{{bias dtype.*must match input dtype}}
# ERROR2: {{^}}VerifyError: {{.*}}{{bias extent 5 must equal output channels 6}}
# ERROR3: {{^}}VerifyError: {{.*}}{{bias must be rank-1.*\(1, 6\)}}
# ERROR4: {{^}}VerifyError: {{.*}}{{bias must carry Partial\(sum\).*Reshard}}
# ERROR5: {{^}}VerifyError: {{.*}}{{dilation must be length-2.*\(1,\)}}
# ERROR6: {{^}}VerifyError: {{.*}}{{dilation values must be positive.*\(-1, 1\)}}
# ERROR9: {{^}}VerifyError: {{.*}}{{input 0.*non-projection.*Reshard}}
# ERROR10: {{^}}VerifyError: {{.*}}{{groups must be positive, got 0}}
# ERROR11: {{^}}VerifyError: {{.*}}{{weight must carry a matching.*mesh axis 0.*Reshard}}
# ERROR12: {{^}}VerifyError: {{.*}}{{input channels 4 must be divisible by groups 3}}
# ERROR13: {{^}}VerifyError: {{.*}}{{output channels 5 must be divisible by groups 2}}
# ERROR14: {{^}}VerifyError: {{.*}}{{padding must be length-2.*\(0,\)}}
# ERROR15: {{^}}VerifyError: {{.*}}{{padding values must be non-negative.*\(-1, 0\)}}
# ERROR16: {{^}}VerifyError: {{.*}}{{rank-4 input and weight}}
# ERROR17: {{^}}VerifyError: {{.*}}{{input 0.*non-projection.*Reshard}}
# ERROR18: {{^}}VerifyError: {{.*}}{{stride must be length-2.*\(1,\)}}
# ERROR19: {{^}}VerifyError: {{.*}}{{stride values must be positive.*\(0, 1\)}}
# ERROR20: {{^}}VerifyError: {{.*}}{{input 0.*non-projection.*Reshard}}
# ERROR21: {{^}}VerifyError: {{.*}}{{weight dtype.*must match input dtype}}
# ERROR22: {{^}}VerifyError: {{.*}}{{weight input-channel extent 3.*channels/groups 2}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class BiasDtype:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f16']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class BiasExtent:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(5,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class BiasRank:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(1, 6), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class ContractionRequiresPartialBias:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 2 @ gpu.g, 2, 8, 8)], x1: Tensor[(4, 4, 3, 3), 'f32', (4, 2 @ gpu.g, 2, 3, 3)], x2: Tensor[(4,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return result


@module(entry='run', target=cpu.Target())
class DilationLength:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1,), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class DilationPositive:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(-1, 1), groups=2)
        return result






@module(entry='run', target=cpu.Target())
class GroupedInputChannelRelationIsUnderivable:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32', (2, 2 @ gpu.g, 2, 7, 7)], x1: Tensor[(6, 2, 3, 3), 'f32', (6, 2 @ gpu.g, 3, 3)], x2: Tensor[(6,), 'f32', (6,) @ {gpu.g @ P('sum')}]):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class GroupsPositive:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=0)
        return result


@module(entry='run', target=cpu.Target())
class InputChannelSplitRequiresWeightPeer:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 2 @ gpu.g, 2, 8, 8)], x1: Tensor[(4, 4, 3, 3), 'f32'], x2: Tensor[(4,), 'f32', (4,) @ {gpu.g @ P('sum')}]):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return result


@module(entry='run', target=cpu.Target())
class InputChannelsDivisible:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 1, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=3)
        return result


@module(entry='run', target=cpu.Target())
class OutputChannelsDivisible:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(5, 2, 3, 3), 'f32'], x2: Tensor[(5,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class PaddingLength:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0,), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class PaddingNonNegative:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(-1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class Rank4Input:

    @func
    def run(x0: Tensor[(4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class SpatialHaloIsUnderivable:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 4, 2 @ gpu.g, 4, 8)], x1: Tensor[(4, 4, 3, 3), 'f32'], x2: Tensor[(4,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return result


@module(entry='run', target=cpu.Target())
class StrideLength:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1,), padding=(0, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class StridePositive:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(0, 1), padding=(0, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class TranslatedSpatialSplitIsUnderivable:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 4, 4 @ gpu.g, 2, 8)], x1: Tensor[(4, 4, 1, 1), 'f32'], x2: Tensor[(4,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(4, 0), dilation=(1, 1), groups=1)
        return result


@module(entry='run', target=cpu.Target())
class WeightDtype:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f16'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class WeightInputChannels:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 3, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class GroupedValue:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        v0 = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return v0


@module(entry='run', target=cpu.Target())
class GroupedValueReference:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        zero = tf.full_like(x0[:, :, :1, :], value=0.0)
        padded = tf.concat((zero, x0, zero), axis=2)
        windows0 = tf.stack((padded[:, 0:2, 0:7:2, 0:5], padded[:, 0:2, 0:7:2, 1:6], padded[:, 0:2, 0:7:2, 2:7], padded[:, 0:2, 1:8:2, 0:5], padded[:, 0:2, 1:8:2, 1:6], padded[:, 0:2, 1:8:2, 2:7], padded[:, 0:2, 2:9:2, 0:5], padded[:, 0:2, 2:9:2, 1:6], padded[:, 0:2, 2:9:2, 2:7]), axis=2)
        patches0 = tf.reshape(windows0, new_shape=(2, 18, 20))
        kernel0 = tf.reshape(x1[0:3, :, :, :], new_shape=(3, 18))
        group0 = tf.reshape(tf.matmul(kernel0, patches0), new_shape=(2, 3, 4, 5))
        windows1 = tf.stack((padded[:, 2:4, 0:7:2, 0:5], padded[:, 2:4, 0:7:2, 1:6], padded[:, 2:4, 0:7:2, 2:7], padded[:, 2:4, 1:8:2, 0:5], padded[:, 2:4, 1:8:2, 1:6], padded[:, 2:4, 1:8:2, 2:7], padded[:, 2:4, 2:9:2, 0:5], padded[:, 2:4, 2:9:2, 1:6], padded[:, 2:4, 2:9:2, 2:7]), axis=2)
        patches1 = tf.reshape(windows1, new_shape=(2, 18, 20))
        kernel1 = tf.reshape(x1[3:6, :, :, :], new_shape=(3, 18))
        group1 = tf.reshape(tf.matmul(kernel1, patches1), new_shape=(2, 3, 4, 5))
        return tf.concat((group0, group1), axis=1) + tf.reshape(x2, new_shape=(6, 1, 1))


@module(entry='run', target=cpu.Target())
class TestConv2dLayoutDescribesResult0:

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class TestConv2dRelationPropagatesSurvivingSplitsInputBatchSplit0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32', (2 @ gpu.g, 4, 7, 7)], x1: Tensor[(6, 2, 3, 3), 'f32'], x2: Tensor[(6,), 'f32']):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class TestConv2dRelationPropagatesSurvivingSplitsWeightAndBiasOutputChannelSplit0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 7, 7), 'f32'], x1: Tensor[(6, 2, 3, 3), 'f32', (2 @ gpu.g, 3, 2, 3, 3)], x2: Tensor[(6,), 'f32', (2 @ gpu.g, 3)]):
        result = tf.conv2d(x0, x1, x2, stride=(2, 1), padding=(1, 0), dilation=(1, 1), groups=2)
        return result


@module(entry='run', target=cpu.Target())
class TestConv2dAcceptsContractionPartial0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 4, 8, 8), 'f32', (1, 2 @ gpu.g, 2, 8, 8)], x1: Tensor[(4, 4, 3, 3), 'f32', (4, 2 @ gpu.g, 2, 3, 3)], x2: Tensor[(4,), 'f32', (4,) @ {gpu.g @ P('sum')}]):
        result = tf.conv2d(x0, x1, x2, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1)
        return result
