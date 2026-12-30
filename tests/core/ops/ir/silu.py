# RUN: roundtrip %s:SiluValue
# RUN: evaluate %s:SiluValue %s:SiluValueReference --rtol 1e-05 --atol 1e-06
# RUN: evaluate %s:SiluBf16Value %s:SiluBf16ValueReference --rtol 0 --atol 0

# RUN: not as_script %s:PartialMaxErrors 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR1


# ERROR0: {{^}}VerifyError: {{.*}}{{Silu}}
# ERROR1: {{^}}VerifyError: {{.*}}{{Silu}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialMaxErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('max')}]):
        result = tf.silu(x0)
        return result


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.silu(x0)
        return result


@module(entry='run', target=cpu.Target())
class SiluValue:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        v0 = tf.silu(x0)
        return v0


@module(entry='run', target=cpu.Target())
class SiluValueReference:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        x = tf.cast(x0, dtype='f32')
        return tf.cast(x / (1.0 + tf.exp(-x)), dtype='f32')


@module(entry='run', target=cpu.Target())
class SiluBf16Value:

    @func
    def run(x0: Tensor[(10000,), 'bf16']):
        sample = tf.cast(tf.cast(x0, 'f32') * 0.37, 'bf16')
        v0 = tf.silu(sample)
        return v0


@module(entry='run', target=cpu.Target())
class SiluBf16ValueReference:

    @func
    def run(x0: Tensor[(10000,), 'bf16']):
        sample = tf.cast(tf.cast(x0, 'f32') * 0.37, 'bf16')
        x = tf.cast(sample, dtype='f32')
        return tf.cast(x / (1.0 + tf.exp(-x)), dtype='bf16')
