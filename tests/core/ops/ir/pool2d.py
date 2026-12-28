# RUN: roundtrip %s:MaxPoolAlias | filecheck %s --check-prefix=MAX-ALIAS
# RUN: roundtrip %s:AvgPoolAlias | filecheck %s --check-prefix=AVG-ALIAS

# MAX-ALIAS: tf.max_pool2d(x, kernel_size=(2, 2), stride=(2, 2))
# AVG-ALIAS: tf.avg_pool2d(x, kernel_size=(2, 2), stride=(2, 2))

# RUN: tilefoundry analyze %s:TestPool2dShapeMatchesTorchWindow0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestPool2dShapeMatchesTorchCeilDropsPaddedWindow0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestPool2dShapeMatchesTorchAsymmetric0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestPool2dLayoutDescribesResult0 | filecheck %s --check-prefix=LAYOUT3
# RUN: tilefoundry analyze %s:TestPool2dRelationPropagatesSurvivingSplitsBatchSplit0 | filecheck %s --check-prefix=LAYOUT4
# RUN: tilefoundry analyze %s:TestPool2dRelationPropagatesSurvivingSplitsChannelSplit0 | filecheck %s --check-prefix=LAYOUT5

# LAYOUT0: result =
# LAYOUT0: # Tensor[(1, 32, 8, 8), {{.*}}]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[(1, 1, 3, 3), {{.*}}]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(1, 1, 5, 10), {{.*}}]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[(2, 4, 4, 4), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]{{$}}
# LAYOUT3-NEXT: return result
# LAYOUT4: result =
# LAYOUT4: # Tensor[{{.*?}}, "{{[^"\n]+}}", ShardLayout( layout=Layout((2, {{(?:1, )?}}4, 4, 4), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT4-NEXT: return result
# LAYOUT5: result =
# LAYOUT5: # Tensor[{{.*?}}, "{{[^"\n]+}}", ShardLayout( layout=Layout((2, 2, 2, 4, 4), {{.*}}), attrs=(S(1),), mesh={{.*?}}){{(?:, "[^"]+")?}}]{{$}}
# LAYOUT5-NEXT: return result

# RUN: evaluate %s:AvgCeilValue %s:AvgCeilValueReference --rtol 1e-05 --atol 1e-05
# RUN: evaluate %s:AvgIncludePadValue %s:AvgIncludePadValueReference --rtol 1e-05 --atol 1e-05
# RUN: evaluate %s:MaxPaddedValue %s:MaxPaddedValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:KernelSizeLength 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:OutputHeightPositive 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:PaddingOverHalfKernel 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: not as_script %s:PartialInput 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: not as_script %s:Rank4Input 2>&1 | filecheck %s --check-prefix=ERROR5
# RUN: not as_script %s:SpatialSplitIsUnderivable 2>&1 | filecheck %s --check-prefix=ERROR6
# RUN: not as_script %s:StaticSpatialExtent 2>&1 | filecheck %s --check-prefix=ERROR7
# RUN: not as_script %s:KindNotPoolKind 2>&1 | filecheck %s --check-prefix=ERROR8


# ERROR1: {{^}}VerifyError: {{.*}}{{kernel_size must be length-2.*\(2,\)}}
# ERROR2: {{^}}VerifyError: {{.*}}{{output height extent must be positive, got 0}}
# ERROR3: {{^}}VerifyError: {{.*}}{{padding \(2, 0\) must be at most half of kernel_size \(2, 2\)}}
# ERROR4: {{^}}VerifyError: {{.*}}{{Partial\(max\).*does not commute}}
# ERROR5: {{^}}VerifyError: {{.*}}{{expects rank-4 NCHW input.*\(4, 7, 7\)}}
# ERROR6: {{^}}VerifyError: {{.*}}{{input 0.*non-projection.*Reshard}}
# ERROR7: {{^}}VerifyError: {{.*}}{{input height and width must be static}}
# ERROR8: {{^}}VerifyError: {{.*}}Pool2D: kind must be PoolKind, got <class 'int'>


from __future__ import annotations

from math import inf

from tilefoundry.dsl import *
from tilefoundry.target import cpu

StaticSpatialExtent_height = DimVar('height', 8, 64)




@module(entry='run', target=cpu.Target())
class KernelSizeLength:

    @func
    def run(x0: Tensor[(1, 32, 16, 16), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2,), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class OutputHeightPositive:

    @func
    def run(x0: Tensor[(1, 1, 2, 8), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(3, 3), stride=(1, 1))
        return result


@module(entry='run', target=cpu.Target())
class PaddingOverHalfKernel:

    @func
    def run(x0: Tensor[(1, 32, 16, 16), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2), padding=(2, 0))
        return result


@module(entry='run', target=cpu.Target())
class PartialInput:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 8, 8), 'f32', (2, 4, 8, 8) @ {gpu.g @ P('max')}]):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class Rank4Input:

    @func
    def run(x0: Tensor[(4, 7, 7), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class SpatialSplitIsUnderivable:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 8, 8), 'f32', (2, 4, 2 @ gpu.g, 4, 8)]):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class StaticSpatialExtent:

    @func
    def run(x0: Tensor[(1, 1, StaticSpatialExtent_height, 16), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class AvgCeilValue:

    @func
    def run(x0: Tensor[(1, 2, 16, 16), 'f32']):
        v0 = tf.avg_pool2d(x0, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ceil_mode=True, count_include_pad=False)
        return v0


@module(entry='run', target=cpu.Target())
class AvgCeilValueReference:

    @func
    def run(x0: Tensor[(1, 2, 16, 16), 'f32']):
        padded_row = tf.full_like(x0[:, :, :1, :], value=0.0)
        padded_height = tf.concat((padded_row, x0, padded_row, padded_row), axis=2)
        padded_column = tf.full_like(padded_height[:, :, :, :1], value=0.0)
        padded = tf.concat((padded_column, padded_height, padded_column, padded_column), axis=3)
        padded_windows = tf.stack((padded[:, :, 0:17:2, 0:17:2], padded[:, :, 0:17:2, 1:18:2], padded[:, :, 0:17:2, 2:19:2], padded[:, :, 1:18:2, 0:17:2], padded[:, :, 1:18:2, 1:18:2], padded[:, :, 1:18:2, 2:19:2], padded[:, :, 2:19:2, 0:17:2], padded[:, :, 2:19:2, 1:18:2], padded[:, :, 2:19:2, 2:19:2]), axis=2)
        mask = tf.full_like(x0, value=1.0)
        valid_row = tf.full_like(mask[:, :, :1, :], value=0.0)
        valid_height = tf.concat((valid_row, mask, valid_row, valid_row), axis=2)
        valid_column = tf.full_like(valid_height[:, :, :, :1], value=0.0)
        valid = tf.concat((valid_column, valid_height, valid_column, valid_column), axis=3)
        valid_windows = tf.stack((valid[:, :, 0:17:2, 0:17:2], valid[:, :, 0:17:2, 1:18:2], valid[:, :, 0:17:2, 2:19:2], valid[:, :, 1:18:2, 0:17:2], valid[:, :, 1:18:2, 1:18:2], valid[:, :, 1:18:2, 2:19:2], valid[:, :, 2:19:2, 0:17:2], valid[:, :, 2:19:2, 1:18:2], valid[:, :, 2:19:2, 2:19:2]), axis=2)
        total = tf.reduce(padded_windows, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        count = tf.reduce(valid_windows, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return total / count


@module(entry='run', target=cpu.Target())
class AvgIncludePadValue:

    @func
    def run(x0: Tensor[(2, 3, 8, 8), 'f32']):
        v0 = tf.avg_pool2d(x0, kernel_size=(3, 3), stride=(1, 2), padding=(1, 1))
        return v0


@module(entry='run', target=cpu.Target())
class AvgIncludePadValueReference:

    @func
    def run(x0: Tensor[(2, 3, 8, 8), 'f32']):
        padded_row = tf.full_like(x0[:, :, :1, :], value=0.0)
        padded_height = tf.concat((padded_row, x0, padded_row), axis=2)
        padded_column = tf.full_like(padded_height[:, :, :, :1], value=0.0)
        padded = tf.concat((padded_column, padded_height, padded_column), axis=3)
        padded_windows = tf.stack((padded[:, :, 0:8:1, 0:7:2], padded[:, :, 0:8:1, 1:8:2], padded[:, :, 0:8:1, 2:9:2], padded[:, :, 1:9:1, 0:7:2], padded[:, :, 1:9:1, 1:8:2], padded[:, :, 1:9:1, 2:9:2], padded[:, :, 2:10:1, 0:7:2], padded[:, :, 2:10:1, 1:8:2], padded[:, :, 2:10:1, 2:9:2]), axis=2)
        return tf.reduce(padded_windows, axes=(2,), keepdim=False, kind=ReduceKind.MEAN)


@module(entry='run', target=cpu.Target())
class MaxPaddedValue:

    @func
    def run(x0: Tensor[(2, 3, 9, 11), 'f32']):
        v0 = tf.max_pool2d(x0, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0))
        return v0


@module(entry='run', target=cpu.Target())
class MaxPaddedValueReference:

    @func
    def run(x0: Tensor[(2, 3, 9, 11), 'f32']):
        padded_row = tf.full_like(x0[:, :, :1, :], value=-inf)
        padded_height = tf.concat((padded_row, x0, padded_row), axis=2)
        padded = padded_height
        padded_windows = tf.stack((padded[:, :, 0:9:2, 0:10:1], padded[:, :, 0:9:2, 1:11:1], padded[:, :, 1:10:2, 0:10:1], padded[:, :, 1:10:2, 1:11:1], padded[:, :, 2:11:2, 0:10:1], padded[:, :, 2:11:2, 1:11:1]), axis=2)
        return tf.reduce(padded_windows, axes=(2,), keepdim=False, kind=ReduceKind.MAX)


@module(entry='run', target=cpu.Target())
class TestPool2dShapeMatchesTorchWindow0:

    @func
    def run(x0: Tensor[(1, 32, 16, 16), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class TestPool2dShapeMatchesTorchCeilDropsPaddedWindow0:

    @func
    def run(x0: Tensor[(1, 1, 5, 5), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2), padding=(1, 1), ceil_mode=True)
        return result


@module(entry='run', target=cpu.Target())
class TestPool2dShapeMatchesTorchAsymmetric0:

    @func
    def run(x0: Tensor[(1, 1, 9, 11), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0))
        return result


@module(entry='run', target=cpu.Target())
class TestPool2dLayoutDescribesResult0:

    @func
    def run(x0: Tensor[(2, 4, 8, 8), 'f32']):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class TestPool2dRelationPropagatesSurvivingSplitsBatchSplit0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 8, 8), 'f32', (2 @ gpu.g, 4, 8, 8)]):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry='run', target=cpu.Target())
class TestPool2dRelationPropagatesSurvivingSplitsChannelSplit0:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(2, 4, 8, 8), 'f32', (2, 2 @ gpu.g, 2, 8, 8)]):
        result = tf.max_pool2d(x0, kernel_size=(2, 2), stride=(2, 2))
        return result


@module(entry="pool", target=cpu.Target())
class MaxPoolAlias:
    @func
    def pool(x: Tensor[(1, 32, 16, 16), "f32"]) -> Tensor[(1, 32, 8, 8), "f32"]:
        return tf.max_pool2d(x, kernel_size=(2, 2), stride=(2, 2))


@module(entry="pool", target=cpu.Target())
class AvgPoolAlias:
    @func
    def pool(x: Tensor[(1, 32, 16, 16), "f32"]) -> Tensor[(1, 32, 8, 8), "f32"]:
        return tf.avg_pool2d(x, kernel_size=(2, 2), stride=(2, 2))


@module(entry="run", target=cpu.Target())
class KindNotPoolKind:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f32"]):
        return tf.pool2d(x, kernel_size=(2, 2), stride=(2, 2), kind=3)
