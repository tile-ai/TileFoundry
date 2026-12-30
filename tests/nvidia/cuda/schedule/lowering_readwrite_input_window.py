"""A scheduled read/write result cannot seed itself from only a parameter window."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="update", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class ReadwriteInputWindow:
    @func
    def update(x: Tensor[(8, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                delta = tf.full_like(tf.empty(Tensor[(4, 4), "f32", (4, 4), "smem"]), value=1.0)
                return tf.schedule((delta, x[4:8, :]), op=T.copy_reduce_async_tensor())

# RUN: roundtrip %s:ReadwriteInputWindow
# RUN: not tilefoundry schedule finalize %s %t.finalized1.py 2>&1 | filecheck %s
# CHECK: caller-owned read/write operand requires a whole compact global tensor copy before launch
