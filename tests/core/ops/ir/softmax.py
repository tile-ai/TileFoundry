# RUN: not as_script %s:PartialSumErrors 2>&1 | filecheck %s --check-prefix=ERROR0


# ERROR0: {{^}}VerifyError: {{.*}}{{SoftMax}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class PartialSumErrors:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 8), 'f32', (2, 8) @ {gpu.g @ P('sum')}]):
        result = tf.softmax(x0, axis=-1)
        return result
