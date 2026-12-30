# RUN: roundtrip %s:TestMatmulCarriesOperandShardRhsNSplitBecomesOutputSplit0
# RUN: tilefoundry analyze %s:TestMatmulCarriesOperandShardRhsNSplitBecomesOutputSplit0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestMatmulCarriesOperandShardLhsMSplitBecomesOutputSplit0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestMatmulCarriesOperandShardKSplitBothOperandsBecomesPartial0 | filecheck %s --check-prefix=LAYOUT2
# RUN: tilefoundry analyze %s:TestMatmulCarriesOperandShardLowerRankBatchedRhsSplitMapsToOutput0 | filecheck %s --check-prefix=LAYOUT3
# RUN: tilefoundry analyze %s:TestMatmulLayoutLiteralsMapShardingNkNSplit0 | filecheck %s --check-prefix=LAYOUT4
# RUN: tilefoundry analyze %s:TestMatmulLayoutLiteralsMapShardingKmMSplit0 | filecheck %s --check-prefix=LAYOUT5
# RUN: tilefoundry analyze %s:TestMatmulLayoutLiteralsMapShardingKmNkKSplit0 | filecheck %s --check-prefix=LAYOUT6

# LAYOUT0: result =
# LAYOUT0: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( layout=Layout((16, 4, 8), {{.*}}), attrs=(S(1),), {{.*}})]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 4, 32), {{.*}}), attrs=(S(0),), {{.*}})]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( layout=Layout((16, 32), {{.*}}), attrs=(P("sum"),), {{.*}})]{{$}}
# LAYOUT2-NEXT: return result
# LAYOUT3: result =
# LAYOUT3: # Tensor[(4, 16, 32), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 16, 4, 8), {{.*}}), attrs=(S(2),), {{.*}})]{{$}}
# LAYOUT3-NEXT: return result
# LAYOUT4: result =
# LAYOUT4: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( {{.*}}attrs=(S(1),), {{.*}})]{{$}}
# LAYOUT4-NEXT: return result
# LAYOUT5: result =
# LAYOUT5: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( {{.*}}attrs=(S(0),), {{.*}})]{{$}}
# LAYOUT5-NEXT: return result
# LAYOUT6: result =
# LAYOUT6: # Tensor[(16, 32), "{{[^"\n]+}}", ShardLayout( {{.*}}attrs=(P("sum"),), {{.*}})]{{$}}
# LAYOUT6-NEXT: return result

# RUN: evaluate %s:Bf16IntoF32KeepsBitsBf16WouldDropValue %s:Bf16IntoF32KeepsBitsBf16WouldDropValueReference --rtol 0 --atol 0
# RUN: evaluate %s:Bf16WithoutOutDtypeIsUnchangedValue %s:Bf16WithoutOutDtypeIsUnchangedValueReference --rtol 0 --atol 0
# RUN: evaluate %s:Fp8IntoF32Value %s:Fp8IntoF32ValueReference --rtol 0 --atol 0
# RUN: evaluate %s:KmKnValue %s:KmKnValueReference --rtol 0 --atol 0
# RUN: evaluate %s:KmNkValue %s:KmNkValueReference --rtol 0 --atol 0
# RUN: evaluate %s:MkKnDefaultValue %s:MkKnDefaultValueReference --rtol 0 --atol 0
# RUN: evaluate %s:MkNkValue %s:MkNkValueReference --rtol 0 --atol 0

# RUN: tilefoundry analyze %s:CpuOnChipKeepsTheNeutralRule | filecheck %s --check-prefix=TYPE5
# RUN: not as_script %s:DoublePartialSameMeshAxis 2>&1 | filecheck %s --check-prefix=ERROR7
# RUN: not as_script %s:DtypeMismatch 2>&1 | filecheck %s --check-prefix=ERROR8
# RUN: tilefoundry analyze %s:EmptyM | filecheck %s --check-prefix=TYPE9
# RUN: tilefoundry analyze %s:Fp8OutDtypeNamesTheResult | filecheck %s --check-prefix=TYPE11
# RUN: not as_script %s:IncompatibleShard 2>&1 | filecheck %s --check-prefix=ERROR12
# RUN: not as_script %s:LhsKSplitRhsUnsplit 2>&1 | filecheck %s --check-prefix=ERROR14
# RUN: not as_script %s:PartialMaxLhs 2>&1 | filecheck %s --check-prefix=ERROR15


# TYPE5: result =
# TYPE5: # Tensor[(64, 32), "f32", "smem"]{{$}}
# TYPE5-NEXT: return result
# ERROR7: {{^}}VerifyError: {{.*}}{{mesh axis 0}}
# ERROR8: {{^}}VerifyError: {{.*}}{{dtype mismatch}}
# TYPE9: result =
# TYPE9: # Tensor[(0, 8), "bf16"]{{$}}
# TYPE9-NEXT: return result
# TYPE11: result =
# TYPE11: # Tensor[(16, 32), "f32"]{{$}}
# TYPE11-NEXT: return result
# ERROR12: {{^}}VerifyError: {{.*}}{{incompatible|more than one}}
# ERROR14: {{^}}VerifyError: {{.*}}{{contraction}}
# ERROR15: {{^}}VerifyError: {{.*}}{{MatMul}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class CpuOnChipKeepsTheNeutralRule:

    @func
    def run(x0: Tensor[(64, 16), 'f32', 'smem'], x1: Tensor[(16, 32), 'f32', 'smem']):
        result = tf.matmul(x0, x1)
        return result




@module(entry='run', target=cpu.Target())
class DoublePartialSameMeshAxis:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (16, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(8, 32), 'bf16', (8, 32) @ {gpu.g @ P('sum')}]):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class DtypeMismatch:

    @func
    def run(x0: Tensor[(16, 8), 'bf16'], x1: Tensor[(8, 32), 'f32']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class EmptyM:

    @func
    def run(x0: Tensor[(0, 16), 'bf16'], x1: Tensor[(16, 8), 'bf16']):
        result = tf.matmul(x0, x1)
        return result




@module(entry='run', target=cpu.Target())
class Fp8OutDtypeNamesTheResult:

    @func
    def run(x0: Tensor[(16, 8), 'fp8e4m3'], x1: Tensor[(8, 32), 'fp8e4m3']):
        result = tf.matmul(x0, x1, out_dtype='f32')
        return result


@module(entry='run', target=cpu.Target())
class IncompatibleShard:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (4 @ gpu.g, 4, 8)], x1: Tensor[(8, 32), 'bf16', (8, 4 @ gpu.g, 8)]):
        result = tf.matmul(x0, x1)
        return result




@module(entry='run', target=cpu.Target())
class LhsKSplitRhsUnsplit:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (16, 4 @ gpu.g, 2)], x1: Tensor[(8, 32), 'bf16']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class PartialMaxLhs:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (16, 8) @ {gpu.g @ P('max')}], x1: Tensor[(8, 32), 'bf16']):
        result = tf.matmul(x0, x1)
        return result




@module(entry='run', target=cpu.Target())
class Bf16IntoF32KeepsBitsBf16WouldDropValue:

    @func
    def run():
        element = tf.zeros(Tensor[(1, 1), "bf16"])
        unit = tf.full_like(element, value=1.0)
        half_ulp = tf.full_like(element, value=2**-8)
        x0 = tf.concat((unit, half_ulp), axis=1)
        x1 = tf.concat((unit, unit), axis=0)
        v0 = tf.matmul(x0, x1, out_dtype='f32')
        return v0


@module(entry='run', target=cpu.Target())
class Bf16IntoF32KeepsBitsBf16WouldDropValueReference:

    @func
    def run():
        element = tf.zeros(Tensor[(1, 1), "bf16"])
        unit = tf.full_like(element, value=1.0)
        half_ulp = tf.full_like(element, value=2**-8)
        x0 = tf.concat((unit, half_ulp), axis=1)
        x1 = tf.concat((unit, unit), axis=0)
        a = tf.cast(x0, dtype='f32')
        b = tf.cast(tf.transpose(x1, perm=(1, 0)), dtype='f32')
        products = tf.reshape(a, new_shape=(1, 1, 2)) * tf.reshape(b, new_shape=(1, 1, 2))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class Bf16WithoutOutDtypeIsUnchangedValue:

    @func
    def run():
        element = tf.zeros(Tensor[(1, 1), "bf16"])
        unit = tf.full_like(element, value=1.0)
        half_ulp = tf.full_like(element, value=2**-8)
        x0 = tf.concat((unit, half_ulp), axis=1)
        x1 = tf.concat((unit, unit), axis=0)
        v0 = tf.matmul(x0, x1)
        return v0


@module(entry='run', target=cpu.Target())
class Bf16WithoutOutDtypeIsUnchangedValueReference:

    @func
    def run():
        element = tf.zeros(Tensor[(1, 1), "bf16"])
        unit = tf.full_like(element, value=1.0)
        half_ulp = tf.full_like(element, value=2**-8)
        x0 = tf.concat((unit, half_ulp), axis=1)
        x1 = tf.concat((unit, unit), axis=0)
        a = tf.cast(x0, dtype='f32')
        b = tf.cast(tf.transpose(x1, perm=(1, 0)), dtype='f32')
        products = tf.reshape(a, new_shape=(1, 1, 2)) * tf.reshape(b, new_shape=(1, 1, 2))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return tf.cast(reduced, dtype='bf16')


@module(entry='run', target=cpu.Target())
class Fp8IntoF32Value:

    @func
    def run(x0: Tensor[(2, 3), 'fp8e4m3'], x1: Tensor[(3, 4), 'fp8e4m3']):
        v0 = tf.matmul(x0, x1, out_dtype='f32')
        return v0


@module(entry='run', target=cpu.Target())
class Fp8IntoF32ValueReference:

    @func
    def run(x0: Tensor[(2, 3), 'fp8e4m3'], x1: Tensor[(3, 4), 'fp8e4m3']):
        a = tf.cast(x0, dtype='f32')
        b = tf.cast(tf.transpose(x1, perm=(1, 0)), dtype='f32')
        products = tf.reshape(a, new_shape=(2, 1, 3)) * tf.reshape(b, new_shape=(1, 4, 3))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class KmKnValue:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(3, 4), 'f32']):
        v0 = tf.matmul(x0, x1, a_layout='KM')
        return v0


@module(entry='run', target=cpu.Target())
class KmKnValueReference:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(3, 4), 'f32']):
        a = tf.cast(tf.transpose(x0, perm=(1, 0)), dtype='f32')
        b = tf.cast(tf.transpose(x1, perm=(1, 0)), dtype='f32')
        products = tf.reshape(a, new_shape=(2, 1, 3)) * tf.reshape(b, new_shape=(1, 4, 3))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class KmNkValue:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(4, 3), 'f32']):
        v0 = tf.matmul(x0, x1, a_layout='KM', b_layout='NK')
        return v0


@module(entry='run', target=cpu.Target())
class KmNkValueReference:

    @func
    def run(x0: Tensor[(3, 2), 'f32'], x1: Tensor[(4, 3), 'f32']):
        a = tf.cast(tf.transpose(x0, perm=(1, 0)), dtype='f32')
        b = tf.cast(x1, dtype='f32')
        products = tf.reshape(a, new_shape=(2, 1, 3)) * tf.reshape(b, new_shape=(1, 4, 3))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class MkKnDefaultValue:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(3, 4), 'f32']):
        v0 = tf.matmul(x0, x1)
        return v0


@module(entry='run', target=cpu.Target())
class MkKnDefaultValueReference:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(3, 4), 'f32']):
        a = tf.cast(x0, dtype='f32')
        b = tf.cast(tf.transpose(x1, perm=(1, 0)), dtype='f32')
        products = tf.reshape(a, new_shape=(2, 1, 3)) * tf.reshape(b, new_shape=(1, 4, 3))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class MkNkValue:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(4, 3), 'f32']):
        v0 = tf.matmul(x0, x1, b_layout='NK')
        return v0


@module(entry='run', target=cpu.Target())
class MkNkValueReference:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(4, 3), 'f32']):
        a = tf.cast(x0, dtype='f32')
        b = tf.cast(x1, dtype='f32')
        products = tf.reshape(a, new_shape=(2, 1, 3)) * tf.reshape(b, new_shape=(1, 4, 3))
        reduced = tf.reduce(products, axes=(2,), keepdim=False, kind=ReduceKind.SUM)
        return reduced


@module(entry='run', target=cpu.Target())
class TestMatmulCarriesOperandShardRhsNSplitBecomesOutputSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16'], x1: Tensor[(8, 32), 'bf16', (8, 4 @ gpu.g, 8)]):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulCarriesOperandShardLhsMSplitBecomesOutputSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (4 @ gpu.g, 4, 8)], x1: Tensor[(8, 32), 'bf16']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulCarriesOperandShardKSplitBothOperandsBecomesPartial0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16', (16, 4 @ gpu.g, 2)], x1: Tensor[(8, 32), 'bf16', (4 @ gpu.g, 2, 32)]):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulCarriesOperandShardLowerRankBatchedRhsSplitMapsToOutput0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16'], x1: Tensor[(4, 8, 32), 'bf16', (4, 8, 4 @ gpu.g, 8)]):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulLayoutLiteralsMapShardingNkNSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'bf16'], x1: Tensor[(32, 8), 'bf16', (4 @ gpu.g, 8, 8)]):
        result = tf.matmul(x0, x1, b_layout='NK')
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulLayoutLiteralsMapShardingKmMSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 16), 'bf16', (8, 4 @ gpu.g, 4)], x1: Tensor[(32, 8), 'bf16']):
        result = tf.matmul(x0, x1, a_layout='KM', b_layout='NK')
        return result


@module(entry='run', target=cpu.Target())
class TestMatmulLayoutLiteralsMapShardingKmNkKSplit0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 16), 'bf16', (4 @ gpu.g, 2, 16)], x1: Tensor[(32, 8), 'bf16', (32, 4 @ gpu.g, 2)]):
        result = tf.matmul(x0, x1, a_layout='KM', b_layout='NK')
        return result
