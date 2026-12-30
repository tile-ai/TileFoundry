# RUN: roundtrip %s:SoftplusValue
# RUN: evaluate %s:SoftplusValue %s:SoftplusValueReference --rtol 1e-05 --atol 1e-06

# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR0


# ERROR0: {{^}}VerifyError: {{.*}}{{Softplus}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (16, 8) @ {gpu.g @ P('sum')}]):
        result = tf.softplus(x0)
        return result


@module(entry='run', target=cpu.Target())
class SoftplusValue:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        v0 = tf.softplus(x0)
        return v0


@module(entry='run', target=cpu.Target())
class SoftplusValueReference:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        return tf.log(1.0 + tf.exp(x0))
