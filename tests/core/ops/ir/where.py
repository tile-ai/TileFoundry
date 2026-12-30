# RUN: roundtrip %s:BroadcastValue
# RUN: evaluate %s:BroadcastValue %s:BroadcastValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:AllInputsMustBroadcast 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:BranchesMustShareDtype 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: tilefoundry analyze %s:ConditionDoesNotAnchorStorage | filecheck %s --check-prefix=TYPE2
# RUN: not as_script %s:ConditionMustBeBool 2>&1 | filecheck %s --check-prefix=ERROR3
# RUN: tilefoundry analyze %s:ShardedScoresAnchorDistribution | filecheck %s --check-prefix=TYPE4


# ERROR0: {{^}}VerifyError: {{.*}}{{cannot broadcast}}
# ERROR1: {{^}}VerifyError: {{.*}}{{data branch dtype mismatch}}
# TYPE2: result =
# TYPE2: # Tensor[(2, 8, 8), "f32", "rmem"]{{$}}
# TYPE2-NEXT: return result
# ERROR3: {{^}}VerifyError: {{.*}}{{condition must have bool dtype}}
# TYPE4: result =
# TYPE4: # Tensor[(2, 16, 8, 8), "f32", ShardLayout( layout=Layout((2, 4, 4, 8, 8), (1024, 256, 64, 8, 1)), attrs=(S(1),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), ), "smem"]{{$}}
# TYPE4-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AllInputsMustBroadcast:

    @func
    def run(x0: Tensor[(2, 4), 'bool'], x1: Tensor[(2, 3), 'f32'], x2: Tensor[(2, 3), 'f32']):
        result = tf.where(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class BranchesMustShareDtype:

    @func
    def run(x0: Tensor[(2, 3), 'bool'], x1: Tensor[(2, 3), 'f32'], x2: Tensor[(2, 3), 'f16']):
        result = tf.where(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class ConditionDoesNotAnchorStorage:

    @func
    def run(x0: Tensor[(8, 8), 'bool'], x1: Tensor[(2, 8, 8), 'f32', 'rmem'], x2: Tensor[(1, 8, 1), 'f32', 'rmem']):
        result = tf.where(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class ConditionMustBeBool:

    @func
    def run(x0: Tensor[(2, 3), 'i64'], x1: Tensor[(2, 3), 'f32'], x2: Tensor[(2, 3), 'f32']):
        result = tf.where(x0, x1, x2)
        return result


@module(entry='run', target=cpu.Target())
class ShardedScoresAnchorDistribution:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 8), 'bool', 'umat'], x1: Tensor[(2, 16, 8, 8), 'f32', (2, 4 @ gpu.g, 4, 8, 8), 'smem'], x2: Tensor[(2, 16, 8, 8), 'f32', (2, 4 @ gpu.g, 4, 8, 8), 'smem']):
        result = tf.where(x0, x1, x2)
        return result




@module(entry='run', target=cpu.Target())
class BroadcastValue:

    @func
    def run(x0: Tensor[(2, 1, 1), 'bool'], x1: Tensor[(2, 3, 4), 'f32'], x2: Tensor[(1, 3, 1), 'f32']):
        v0 = tf.where(x0, x1, x2)
        return v0


@module(entry='run', target=cpu.Target())
class BroadcastValueReference:

    @func
    def run(x0: Tensor[(2, 1, 1), 'bool'], x1: Tensor[(2, 3, 4), 'f32'], x2: Tensor[(1, 3, 1), 'f32']):
        mask = tf.cast(x0, dtype='f32')
        return mask * x1 + (1.0 - mask) * x2
