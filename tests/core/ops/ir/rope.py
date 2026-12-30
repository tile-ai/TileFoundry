# RUN: roundtrip %s:PartialSumQPasses
# RUN: not as_script %s:MismatchedHeadDims 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:MismatchedRanks 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:OddHeadDim 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:PartialMaxQErrors 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: tilefoundry analyze %s:PartialSumQPasses | filecheck %s --check-prefix=TYPE4


# ERROR0: {{^}}VerifyError: {{.*}}{{!= k head_dim}}
# ERROR1: {{^}}VerifyError: {{.*}}{{q rank 3 != k rank 2}}
# ERROR2: {{^}}VerifyError: {{.*}}{{head_dim 127 must be even}}
# ERROR3: {{^}}VerifyError: {{.*}}{{RoPE}}
# TYPE4: result =
# TYPE4: # Tuple[Tensor[(1, 32, 128), "bf16", ShardLayout( layout=Layout((1, 32, 128), (0, 128, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )], Tensor[(1, 4, 128), "bf16"]]{{$}}
# TYPE4-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class MismatchedHeadDims:

    @func
    def run(x0: Tensor[(1, 32, 128), 'bf16'], x1: Tensor[(1, 4, 64), 'bf16'], x2: Tensor[(4096, 128), 'bf16'], x3: Tensor[(4096, 128), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cpu.Target())
class MismatchedRanks:

    @func
    def run(x0: Tensor[(1, 32, 128), 'bf16'], x1: Tensor[(32, 128), 'bf16'], x2: Tensor[(4096, 128), 'bf16'], x3: Tensor[(4096, 128), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cpu.Target())
class OddHeadDim:

    @func
    def run(x0: Tensor[(1, 32, 127), 'bf16'], x1: Tensor[(1, 4, 127), 'bf16'], x2: Tensor[(4096, 127), 'bf16'], x3: Tensor[(4096, 127), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cpu.Target())
class PartialMaxQErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 32, 128), 'bf16', (1, 32, 128) @ {gpu.g @ P('max')}], x1: Tensor[(1, 4, 128), 'bf16'], x2: Tensor[(4096, 128), 'bf16'], x3: Tensor[(4096, 128), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumQPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(1, 32, 128), 'bf16', (1, 32, 128) @ {gpu.g @ P('sum')}], x1: Tensor[(1, 4, 128), 'bf16'], x2: Tensor[(4096, 128), 'bf16'], x3: Tensor[(4096, 128), 'bf16'], x4: Tensor[(1,), 'i32']):
        result = tf.rope(x0, x1, x2, x3, x4)
        return result
