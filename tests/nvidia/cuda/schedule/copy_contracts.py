# RUN: not as_script %s:Repeated 2>&1 | filecheck %s --check-prefix=REPEAT
# RUN: not as_script %s:BadOrder 2>&1 | filecheck %s --check-prefix=ORDER
# RUN: not as_script %s:SharedSource 2>&1 | filecheck %s --check-prefix=SOURCE
# REPEAT: {{^}}VerifyError:
# REPEAT: transfer tiling is not yet supported
# ORDER: {{^}}VerifyError:
# ORDER: is not a permutation
# SOURCE: {{^}}VerifyError:
# SOURCE: src:

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class Repeated:
    @func
    def copy(x: Tensor[(4,), "bf16", "gmem"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                return tf.schedule((x, tf.empty(Tensor[(4,), "bf16", (4,), "smem"])), op=T.copy_async(), repeat=(2,))


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class BadOrder:
    @func
    def copy(x: Tensor[(4,), "bf16", "gmem"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                return tf.schedule((x, tf.empty(Tensor[(4,), "bf16", (4,), "smem"])), op=T.copy_async(), order=(1,))


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class SharedSource:
    @func
    def copy(x: Tensor[(4,), "bf16", "smem"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("lane",)):
                return tf.schedule((x, tf.empty(Tensor[(4,), "bf16", (4,), "smem"])), op=T.copy_async())
