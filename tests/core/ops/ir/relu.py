# RUN: roundtrip %s:PartialMaxPasses
# RUN: tilefoundry analyze %s:PartialMaxPasses | filecheck %s --check-prefix=TYPE0
# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR1


# TYPE0: result =
# TYPE0: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("max"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE0-NEXT: return result
# ERROR1: {{^}}VerifyError: {{.*}}{{ReLU}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialMaxPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.relu(x0)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.relu(x0)
        return result
