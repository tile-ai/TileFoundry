# RUN: roundtrip %s:BinaryLiteralArithmeticIsBroadcast
# RUN: tilefoundry analyze %s:BinaryLiteralArithmeticIsBroadcast | filecheck %s --check-prefix=TYPE0
# RUN: tilefoundry analyze %s:BinaryLiteralScaleKeepsPartialSum | filecheck %s --check-prefix=TYPE1
# RUN: not as_script %s:BinaryLiteralShiftRefusesPartialSum 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: tilefoundry analyze %s:BinaryPlainBesideSplitIsSplit | filecheck %s --check-prefix=TYPE3
# RUN: tilefoundry analyze %s:BinaryPlainScalarOnASliceKeepsItsMesh | filecheck %s --check-prefix=TYPE4
# RUN: tilefoundry analyze %s:BinaryReadsVaryingOnATopologyTheFirstOperandOmits | filecheck %s --check-prefix=TYPE5
# RUN: tilefoundry analyze %s:BinaryVaryingScalarMakesAPlainOperandVarying | filecheck %s --check-prefix=TYPE6
# RUN: tilefoundry analyze %s:BitcastOfAVaryingSmemRingStatesAndKeepsVarying | filecheck %s --check-prefix=TYPE7
# RUN: tilefoundry analyze %s:IndexAddVaryingSrcMakesDstVarying | filecheck %s --check-prefix=TYPE8
# RUN: tilefoundry analyze %s:IndexCopyVaryingIndexMakesDstVarying | filecheck %s --check-prefix=TYPE9
# RUN: tilefoundry analyze %s:IndexSelectFromASharedTileByAVaryingRowIsVarying | filecheck %s --check-prefix=TYPE10
# RUN: not as_script %s:IndexSelectPartialResultRefusesAVaryingIndex 2>&1 | filecheck %s --check-prefix=ERROR11
# RUN: tilefoundry analyze %s:IndexSelectPlainIndexKeepsAPlainTablePlain | filecheck %s --check-prefix=TYPE12
# RUN: tilefoundry analyze %s:IndexSelectVaryingIndexMakesAPlainTableVarying | filecheck %s --check-prefix=TYPE13
# RUN: tilefoundry analyze %s:IndexSelectVaryingOnAnotherAxisStructureOfOneTopologyIsVaryingEverywhere | filecheck %s --check-prefix=TYPE14
# RUN: tilefoundry analyze %s:InsertSliceUpdateVaryingOnATopologyTheDstOmits | filecheck %s --check-prefix=TYPE15
# RUN: tilefoundry analyze %s:InsertSliceVaryingOffsetKeepsASharedCopyBroadcast | filecheck %s --check-prefix=TYPE16
# RUN: tilefoundry analyze %s:InsertSliceVaryingUpdateMakesDstVarying | filecheck %s --check-prefix=TYPE17
# RUN: tilefoundry analyze %s:InsertSliceVaryingUpdatePerCtaKeepsASharedCopyBroadcast | filecheck %s --check-prefix=TYPE18
# RUN: tilefoundry analyze %s:LayerNormVaryingWeightMakesXVarying | filecheck %s --check-prefix=TYPE19
# RUN: tilefoundry analyze %s:RepeatInterleaveVaryingOnASliceKeepsItsMesh | filecheck %s --check-prefix=TYPE20
# RUN: tilefoundry analyze %s:RepeatInterleaveVaryingOnEveryUnitKeepsItsMesh | filecheck %s --check-prefix=TYPE21
# RUN: tilefoundry analyze %s:RmsNormVaryingWeightMakesXVarying | filecheck %s --check-prefix=TYPE22
# RUN: tilefoundry analyze %s:RopePartialQKeepsPartialBesideBroadcastTables | filecheck %s --check-prefix=TYPE23
# RUN: tilefoundry analyze %s:RopeVaryingTableMakesQAndKVarying | filecheck %s --check-prefix=TYPE24
# RUN: tilefoundry analyze %s:SliceVaryingStartMakesTheWindowVarying | filecheck %s --check-prefix=TYPE25


# TYPE0: result =
# TYPE0: # Tensor[(4,), "f32"]{{$}}
# TYPE0-NEXT: return result
# TYPE1: result =
# TYPE1: # Tensor[(4,), "f32", ShardLayout( layout=Layout((4,), (1,)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE1-NEXT: return result
# ERROR2: {{^}}VerifyError: {{.*}}{{ADD.*Partial\(reduction='sum'\) and Broadcast\(\)}}
# TYPE3: result =
# TYPE3: # Tensor[(4,), "f32", ShardLayout( layout=Layout((2, 2), (2, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE3-NEXT: return result
# TYPE4: result =
# TYPE4: # Tensor[(4,), "f32", ShardLayout( layout=Layout((4,), (1,)), attrs=(B(),), mesh=Mesh((Topology("gpu", 2),), layout=ComposedLayout( inner=None, offset=0, outer=Layout((1,), (1,)), ), names=("g",)), )]{{$}}
# TYPE4-NEXT: return result
# TYPE5: result =
# TYPE5: # Tensor[(4,), "f32", ShardLayout( layout=Layout((4,), (1,)), attrs=(V(), V()), mesh=Mesh((Topology("cta", 4), Topology("thread", 32)), layout=(4, 32), names=("c", "t")), ), "rmem"]{{$}}
# TYPE5-NEXT: return result
# TYPE6: result =
# TYPE6: # Tensor[(4,), "f32", ShardLayout( layout=Layout((4,), (1,)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE6-NEXT: return result
# TYPE7: result =
# TYPE7: # Tensor[(64, 80), "bf16", ShardLayout( layout=ComposedLayout( inner=Swizzle(3, 3, 3), offset=0, outer=Layout(((4, 16), (10, 8)), ((16, 1), (512, 64))), ), attrs=(V(),), mesh=Mesh((Topology("cta", 2),), layout=(2,), names=("n",)), ), "smem"]{{$}}
# TYPE7-NEXT: return result
# TYPE8: result =
# TYPE8: # Tensor[(8, 4), "f32", ShardLayout( layout=Layout((8, 4), (4, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE8-NEXT: return result
# TYPE9: result =
# TYPE9: # Tensor[(8, 4), "f32", ShardLayout( layout=Layout((8, 4), (4, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE9-NEXT: return result
# TYPE10: result =
# TYPE10: # Tensor[(1, 3), "f32", ShardLayout( layout=Layout((1, 3), (0, 1)), attrs=(V(),), mesh=Mesh((Topology("thread", 4),), layout=(4,), names=("t",)), ), "smem"]{{$}}
# TYPE10-NEXT: return result
# ERROR11: {{^}}VerifyError: {{.*}}{{Partial result cannot combine with a Varying operand}}
# TYPE12: result =
# TYPE12: # Tensor[(3, 4), "f32"]{{$}}
# TYPE12-NEXT: return result
# TYPE13: result =
# TYPE13: # Tensor[(3, 4), "f32", ShardLayout( layout=Layout((3, 4), (4, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE13-NEXT: return result
# TYPE14: result =
# TYPE14: # Tensor[(2, 4), "f32", ShardLayout( layout=Layout((2, 4), (1, 2)), attrs=(V(), V()), mesh=Mesh((Topology("thread", 32),), layout=(4, 8), names=("w", "l")), ), "rmem"]{{$}}
# TYPE14-NEXT: return result
# TYPE15: result =
# TYPE15: # Tensor[(8,), "f32", ShardLayout( layout=Layout((8,), (1,)), attrs=(V(), V()), mesh=Mesh((Topology("cta", 4), Topology("thread", 32)), layout=(4, 32), names=("c", "t")), ), "rmem"]{{$}}
# TYPE15-NEXT: return result
# TYPE16: result =
# TYPE16: # Tensor[(8,), "f32"]{{$}}
# TYPE16-NEXT: return result
# TYPE17: result =
# TYPE17: # Tensor[(8,), "f32", ShardLayout( layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE17-NEXT: return result
# TYPE18: result =
# TYPE18: # Tensor[(8,), "f32"]{{$}}
# TYPE18-NEXT: return result
# TYPE19: result =
# TYPE19: # Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE19-NEXT: return result
# TYPE20: result =
# TYPE20: # Tensor[(8,), "f32", ShardLayout( layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=ComposedLayout( inner=None, offset=0, outer=Layout((1,), (1,)), ), names=("g",)), )]{{$}}
# TYPE20-NEXT: return result
# TYPE21: result =
# TYPE21: # Tensor[(8,), "f32", ShardLayout( layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE21-NEXT: return result
# TYPE22: result =
# TYPE22: # Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE22-NEXT: return result
# TYPE23: result =
# TYPE23: # Tuple[Tensor[(1, 2, 8), "bf16", ShardLayout( layout=Layout((1, 2, 8), (0, 8, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )], Tensor[(1, 2, 8), "bf16"]]{{$}}
# TYPE23-NEXT: return result
# TYPE24: result =
# TYPE24: # Tuple[Tensor[(1, 2, 8), "bf16", ShardLayout( layout=Layout((1, 2, 8), (0, 8, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )], Tensor[(1, 2, 8), "bf16", ShardLayout( layout=Layout((1, 2, 8), (0, 8, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]]{{$}}
# TYPE24-NEXT: return result
# TYPE25: result =
# TYPE25: # Tensor[(2,), "f32", ShardLayout( layout=Layout((2,), (1,)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE25-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryLiteralArithmeticIsBroadcast:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        v0 = 0.5
        v1 = 1.0
        v2 = tf.mul(v0, v1)
        result = tf.mul(x0, v2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryLiteralScaleKeepsPartialSum:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ {gpu.g @ P('sum')}]):
        v0 = 0.5
        result = tf.mul(x0, v0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryLiteralShiftRefusesPartialSum:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ {gpu.g @ P('sum')}]):
        v0 = 1.0
        result = tf.add(x0, v0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryPlainBesideSplitIsSplit:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', ((2 @ gpu.g, 2), (2, 1))], x1: Tensor[(4,), 'f32']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryPlainScalarOnASliceKeepsItsMesh:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ gpu[:1]], x1: Tensor[(), 'f32', 'umat']):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryReadsVaryingOnATopologyTheFirstOperandOmits:
    cta = Mesh((Topology('cta', 4),), layout=(4,), names=('c',))
    thread = Mesh((Topology('thread', 32),), layout=(32,), names=('t',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ {cta.c @ V()}, 'rmem'], x1: Tensor[(4,), 'f32', (4,) @ {thread.t @ V()}, 'rmem']):
        result = tf.add(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class BinaryVaryingScalarMakesAPlainOperandVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32'], x1: Tensor[(), 'f32', () @ {gpu.g @ V()}]):
        result = tf.mul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class BitcastOfAVaryingSmemRingStatesAndKeepsVarying:
    cta = Mesh((Topology('cta', 2),), layout=(2,), names=('n',))

    @func
    def run(x0: Tensor[(80, 64), 'bf16', (Layout(((10, 8), (4, 16)), ((512, 64), (16, 1))) | Swizzle(3, 3, 3)) @ {cta.n @ V()}, 'smem']):
        result = tf.bitcast(x0, layout=(Layout(((4, 16), (10, 8)), ((16, 1), (512, 64))) | Swizzle(3, 3, 3)) @ {cta.n @ V()})
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class IndexAddVaryingSrcMakesDstVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8, 4), 'f32'], x1: Tensor[(3,), 'i64'], x2: Tensor[(3, 4), 'f32', (3, 4) @ {gpu.g @ V()}]):
        result = tf.index_add(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class IndexCopyVaryingIndexMakesDstVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8, 4), 'f32'], x1: Tensor[(3,), 'i64', (3,) @ {gpu.g @ V()}], x2: Tensor[(3, 4), 'f32']):
        result = tf.index_copy(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class IndexSelectFromASharedTileByAVaryingRowIsVarying:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('t',))

    @func
    def run(x0: Tensor[(4, 3), 'f32', 'smem'], x1: Tensor[(1,), 'i64', (1,) @ {thread.t @ V()}, 'rmem']):
        result = tf.index_select(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class IndexSelectPartialResultRefusesAVaryingIndex:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8, 4), 'f32', ((2 @ gpu.g, 4, 4), (16, 4, 1))], x1: Tensor[(3,), 'i64', (3,) @ {gpu.g @ V()}]):
        result = tf.index_select(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class IndexSelectPlainIndexKeepsAPlainTablePlain:

    @func
    def run(x0: Tensor[(8, 4), 'f32'], x1: Tensor[(3,), 'i64']):
        result = tf.index_select(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class IndexSelectVaryingIndexMakesAPlainTableVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8, 4), 'f32'], x1: Tensor[(3,), 'i64', (3,) @ {gpu.g @ V()}]):
        result = tf.index_select(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class IndexSelectVaryingOnAnotherAxisStructureOfOneTopologyIsVaryingEverywhere:
    thread = Mesh((Topology('thread', 32),), layout=(4, 8), names=('w', 'l'))
    thread_2 = Mesh((Topology('thread', 32),), layout=(32,), names=('t',))

    @func
    def run(x0: Tensor[(16, 4), 'f32', (16, 4) @ {thread.w @ V()}, 'rmem'], x1: Tensor[(2,), 'i64', (2,) @ {thread_2.t @ V()}, 'rmem']):
        result = tf.index_select(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class InsertSliceUpdateVaryingOnATopologyTheDstOmits:
    thread = Mesh((Topology('thread', 32),), layout=(32,), names=('t',))
    cta = Mesh((Topology('cta', 4),), layout=(4,), names=('c',))

    @func
    def run(x0: Tensor[(8,), 'f32', (8,) @ {thread.t @ V()}, 'rmem'], x1: Tensor[(2,), 'f32', (2,) @ {cta.c @ V()}, 'rmem'], x2: Tensor[(), 'i32']):
        result = tf.insert_slice(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class InsertSliceVaryingOffsetKeepsASharedCopyBroadcast:
    cta = Mesh((Topology('cta', 4),), layout=(4,), names=('c',))

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(2,), 'f32'], x2: Tensor[(), 'i32', () @ {cta.c @ V()}]):
        result = tf.insert_slice(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class InsertSliceVaryingUpdateMakesDstVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(2,), 'f32', (2,) @ {gpu.g @ V()}], x2: Tensor[(), 'i32']):
        result = tf.insert_slice(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class InsertSliceVaryingUpdatePerCtaKeepsASharedCopyBroadcast:
    cta = Mesh((Topology('cta', 4),), layout=(4,), names=('c',))

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(2,), 'f32', (2,) @ {cta.c @ V()}], x2: Tensor[(), 'i32']):
        result = tf.insert_slice(x0, x1, x2)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class LayerNormVaryingWeightMakesXVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32', (8,) @ {gpu.g @ V()}], x2: Tensor[(8,), 'f32']):
        result = tf.layer_norm(x0, x1, x2, axis=-1, eps=1e-05)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class RepeatInterleaveVaryingOnASliceKeepsItsMesh:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ {gpu[:1].g @ V()}]):
        result = tf.repeat_interleave(x0, repeats=2, axis=0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class RepeatInterleaveVaryingOnEveryUnitKeepsItsMesh:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4,), 'f32', (4,) @ {gpu.g @ V()}]):
        result = tf.repeat_interleave(x0, repeats=2, axis=0)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class RmsNormVaryingWeightMakesXVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8,), 'f32', (8,) @ {gpu.g @ V()}]):
        result = tf.rms_norm(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class RopePartialQKeepsPartialBesideBroadcastTables:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 2, 8), 'bf16', (1, 2, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(1, 2, 8), 'bf16'], x2: Tensor[(16, 8), 'bf16'], x3: Tensor[(16, 8), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class RopeVaryingTableMakesQAndKVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 2, 8), 'bf16'], x1: Tensor[(1, 2, 8), 'bf16'], x2: Tensor[(16, 8), 'bf16', (16, 8) @ {gpu.g @ V()}], x3: Tensor[(16, 8), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class SliceVaryingStartMakesTheWindowVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(8,), 'f32'], start: Tensor[(), 'i64', () @ {gpu.g @ V()}]):
        result = tf.slice(x0, (start,), sizes=(2,), strides=(1,))
        return result
