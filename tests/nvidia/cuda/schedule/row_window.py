# RUN: tilefoundry schedule finalize %s %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py
# RUN: roundtrip %s --prepare lower

# CHECK: T.ptr_of(value[2:2 + 1, 0:0 + 1]), layout=(1, 32), shape=(1, 32)

"""One row of a shared tile, read as its own window."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class RowWindow:
    @func
    def run(x: Tensor[(4, 32), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                tile = tf.schedule((x, tf.empty(Tensor[(4, 32), "f32", (4, 32), "smem"])), op=T.copy())
                return tf.schedule((tile[2:3, :], tf.empty(Tensor[(1, 32), "f32"])), op=T.copy())
