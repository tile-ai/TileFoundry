"""A sharded tuple-returning Op keeps its Partial cotangent unreduced until Reshard."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target(), topologies=(Topology("gpu", 2),))
class TopkSharded:
    mesh = Mesh(("gpu",), (2,), names=("shard",))

    @func
    def forward(
        x: Tensor[(8 @ mesh.shard, 4), "f32", "gmem"],
        w: Tensor[(4 @ mesh.shard, 6), "f32", "gmem"],
    ):
        with mesh:
            full = tf.reshard(w, layout=(4, 6), storage="gmem")
            pair = tf.topk(full, k=2, axis=-1)
            return tf.matmul(x, pair[0])
