# RUN: not tilefoundry schedule finalize %s %t.lowered.py 2>&1 | filecheck %s
# CHECK: src: could not satisfy every tensormap: one dim per mode of the tile, the mode at step 1 first

"""A TMA load from a global tensor whose elements are two apart."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="load", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 32)))
class StridedGlobal:
    @func
    def load(x: Tensor[(64, 64), "f32", ((64, 64), (128, 2))]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                staged = tf.schedule((x, tf.empty(Tensor[(64, 64), "f32", (64, 64), "smem"])), op=T.copy_async_tensor())
                return tf.schedule((staged, tf.empty(Tensor[(64, 64), "f32"])), op=T.copy_async_tensor())
