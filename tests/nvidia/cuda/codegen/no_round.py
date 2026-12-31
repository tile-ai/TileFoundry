# RUN: tilefoundry schedule finalize %s:NoRound %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py

# CHECK: for i in range(0, 1, 1):
# CHECK: for _j in range(0, i, 1):

"""A loop of ``i`` rounds where ``i`` is only 0, so its index takes no value."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TILE = Tensor[(32,), "f32", Layout((32,), (1,)), "smem"]


@module(
    entry="run",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 64)),
)
class NoRound:
    """The inner loop runs ``i`` rounds under an outer loop of one round, so it runs none."""

    @func
    def run(a: Tensor[(2, 32), "f32"]) -> Tensor[(1, 32), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(2, 32), names=("warp", "lane")) as threads:
                with threads[0, :1] as _loader:
                    tile = tf.schedule((a[0, :], tf.zeros(TILE)), op=T.copy())
                out = tf.zeros(Tensor[(1, 32), "f32"])
                for i in range(1):
                    kept = tile
                    for _j in range(i):
                        with threads[0, :1] as _loader:
                            kept = tf.schedule((a[1, :], kept), op=T.copy())
                    with threads[1, :32] as _reader:
                        out = tf.insert_slice(out, tf.reshape(kept, (1, 32)), (i, 0))
                return out
