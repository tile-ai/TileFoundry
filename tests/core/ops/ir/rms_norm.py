# RUN: not as_script %s:LastDimMismatchRejected 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:PartialInputRejected 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:Rank2WeightRejected 2>&1 | filecheck %s --check-prefix=ERROR2


# ERROR0: {{^}}VerifyError: {{.*}}{{last dim}}
# ERROR1: {{^}}VerifyError: {{.*}}{{x carries Partial}}
# ERROR2: {{^}}VerifyError: {{.*}}{{weight must be rank-1}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class LastDimMismatchRejected:

    @func
    def run(x0: Tensor[(4, 2048), 'bf16'], x1: Tensor[(1024,), 'f32']):
        result = tf.rms_norm(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class PartialInputRejected:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 2048), 'bf16', (4, 2048) @ {gpu.g @ P('sum')}], x1: Tensor[(2048,), 'f32']):
        result = tf.rms_norm(x0, x1)
        return result


@module(entry='run', target=cpu.Target())
class Rank2WeightRejected:

    @func
    def run(x0: Tensor[(4, 2048), 'bf16'], x1: Tensor[(1, 2048), 'f32']):
        result = tf.rms_norm(x0, x1)
        return result
