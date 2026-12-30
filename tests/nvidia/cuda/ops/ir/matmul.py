# RUN: roundtrip %s:CudaFp8RegisterLhsReadsLikeRs
# RUN: tilefoundry analyze %s:CudaFp8RegisterLhsReadsLikeRs | filecheck %s --check-prefix=TYPE0
# RUN: tilefoundry analyze %s:CudaFp8RegistersReadThroughTheSm89Atom | filecheck %s --check-prefix=TYPE1
# RUN: tilefoundry analyze %s:CudaLogicalOperandsKeepTheNeutralRule | filecheck %s --check-prefix=TYPE2
# RUN: tilefoundry analyze %s:CudaOnChipResultIsWhereTheMmaWritesIt | filecheck %s --check-prefix=TYPE3
# RUN: not as_script %s:CudaOnChipWithoutAnMmaIsRefused 2>&1 | filecheck %s --check-prefix=ERROR4
# RUN: tilefoundry analyze %s:CudaPlainOperandsMakeTheProductPlain | filecheck %s --check-prefix=TYPE5
# RUN: tilefoundry analyze %s:CudaVaryingLhsMakesTheProductVarying | filecheck %s --check-prefix=TYPE6
# RUN: tilefoundry analyze %s:CudaVaryingRhsMakesTheProductVarying | filecheck %s --check-prefix=TYPE7


# TYPE0: result =
# TYPE0: # Tensor[(64, 32), "f32", "rmem"]{{$}}
# TYPE0-NEXT: return result
# TYPE1: result =
# TYPE1: # Tensor[(16, 8), "f32", "rmem"]{{$}}
# TYPE1-NEXT: return result
# TYPE2: result =
# TYPE2: # Tensor[(64, 32), "bf16"]{{$}}
# TYPE2-NEXT: return result
# TYPE3: result =
# TYPE3: # Tensor[(64, 32), "f32", "rmem"]{{$}}
# TYPE3-NEXT: return result
# ERROR4: {{^}}VerifyError: {{.*}}{{no nvidia.h200_sxm MMA reads lhs f32 smem and rhs f32 smem into f32}}
# TYPE5: result =
# TYPE5: # Tensor[(4, 6), "f32"]{{$}}
# TYPE5-NEXT: return result
# TYPE6: result =
# TYPE6: # Tensor[(4, 6), "f32", ShardLayout( layout=Layout((4, 6), (6, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE6-NEXT: return result
# TYPE7: result =
# TYPE7: # Tensor[(4, 6), "f32", ShardLayout( layout=Layout((4, 6), (6, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE7-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class CudaFp8RegisterLhsReadsLikeRs:

    @func
    def run(x0: Tensor[(64, 32), 'fp8e4m3', 'rmem'], x1: Tensor[(32, 32), 'fp8e4m3', 'smem']):
        result = tf.matmul(x0, x1, out_dtype='f32')
        return result


@module(entry='run', target=cuda.Target('nvidia.rtx_6000_ada'))
class CudaFp8RegistersReadThroughTheSm89Atom:

    @func
    def run(x0: Tensor[(16, 32), 'fp8e4m3', 'rmem'], x1: Tensor[(32, 8), 'fp8e4m3', 'rmem']):
        result = tf.matmul(x0, x1, out_dtype='f32')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class CudaLogicalOperandsKeepTheNeutralRule:

    @func
    def run(x0: Tensor[(64, 16), 'bf16'], x1: Tensor[(16, 32), 'bf16']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class CudaOnChipResultIsWhereTheMmaWritesIt:

    @func
    def run(x0: Tensor[(64, 16), 'bf16', 'smem'], x1: Tensor[(16, 32), 'bf16', 'smem']):
        result = tf.matmul(x0, x1, out_dtype='f32')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class CudaOnChipWithoutAnMmaIsRefused:

    @func
    def run(x0: Tensor[(64, 16), 'f32', 'smem'], x1: Tensor[(16, 32), 'f32', 'smem']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class CudaPlainOperandsMakeTheProductPlain:

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8, 6), 'f32']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class CudaVaryingLhsMakesTheProductVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4, 8) @ {gpu.g @ V()}], x1: Tensor[(8, 6), 'f32']):
        result = tf.matmul(x0, x1)
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class CudaVaryingRhsMakesTheProductVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32'], x1: Tensor[(8, 6), 'f32', (8, 6) @ {gpu.g @ V()}]):
        result = tf.matmul(x0, x1)
        return result
