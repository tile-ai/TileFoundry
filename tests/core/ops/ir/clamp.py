# RUN: roundtrip %s:ScalarBoundsValue
# RUN: evaluate %s:ScalarBoundsValue %s:ScalarBoundsValueReference --rtol 1e-05 --atol 1e-05

# RUN: tilefoundry analyze %s:PartialMaxPasses | filecheck %s --check-prefix=TYPE0
# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR1


# TYPE0: result =
# TYPE0: # Tensor[(16, 8), "f32", ShardLayout( layout=Layout((16, 8), (8, 1)), attrs=(P("max"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE0-NEXT: return result
# ERROR1: {{^}}VerifyError: {{.*}}{{Clamp}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialMaxPasses:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.clamp(x0, min_val=-1.0, max_val=1.0)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.clamp(x0, min_val=-1.0, max_val=1.0)
        return result


@module(entry='run', target=cpu.Target())
class ScalarBoundsValue:

    @func
    def run():
        positions = tf.arange(Tensor[(32,), "i64"])
        line = tf.cast(positions, "f32") * (4.0 / 31.0) - 2.0
        x0 = tf.reshape(line, new_shape=(4, 8))
        v0 = tf.clamp(x0, min_val=-1.0, max_val=1.0)
        return v0


@module(entry='run', target=cpu.Target())
class ScalarBoundsValueReference:

    @func
    def run():
        positions = tf.arange(Tensor[(32,), "i64"])
        line = tf.cast(positions, "f32") * (4.0 / 31.0) - 2.0
        x0 = tf.reshape(line, new_shape=(4, 8))
        return tf.minimum(tf.maximum(x0, -1.0), 1.0)
