# RUN: roundtrip %s:NonConcatSplitPropagates
# RUN: not as_script %s:FirstInputConcatSplitRejected 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: tilefoundry analyze %s:NonConcatSplitPropagates | filecheck %s --check-prefix=TYPE1


# ERROR0: {{^}}VerifyError: {{.*}}{{input 0.*concat axis 0.*Reshard before Concat}}
# TYPE1: result =
# TYPE1: # Tensor[(8, 8), "f32", ShardLayout( layout=Layout((8, 4, 2), (8, 2, 1)), attrs=(S(1),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE1-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class FirstInputConcatSplitRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4 @ gpu.g, 8)], x1: Tensor[(6, 8), 'f32']):
        result = tf.concat((x0, x1), axis=0)
        return result


@module(entry='run', target=cpu.Target())
class NonConcatSplitPropagates:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4, 4 @ gpu.g, 2)], x1: Tensor[(4, 8), 'f32']):
        result = tf.concat((x0, x1), axis=0)
        return result
