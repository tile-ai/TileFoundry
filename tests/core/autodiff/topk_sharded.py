# RUN: gradients %s:TopkSharded --wrt x,w --details | filecheck %s --check-prefix=CASE65 --match-full-lines
# RUN: tilefoundry autodiff %s:TopkSharded %t.case65.py --wrt x,w
# RUN: roundtrip %t.case65.py:TopkShardedForward
# RUN: roundtrip %t.case65.py:TopkShardedBackward
# RUN: as_script %t.case65.py:TopkShardedForward %t.case65.py:TopkShardedBackward > %t.printed
# RUN: diff %t.case65.py %t.printed

# CASE65: reshards length = 1
# CASE65: reshards[0] = "(Partial(reduction='sum'),) -> (Split(axis=0),)"
# CASE65: saved keys = ["pair[1]", "v2", "x"]
# CASE65: saved["pair[1]"].shape length = 2
# CASE65: saved["pair[1]"].shape[0] = 4
# CASE65: saved["pair[1]"].shape[1] = 2
# CASE65: saved.v2.shape length = 2
# CASE65: saved.v2.shape[0] = 4
# CASE65: saved.v2.shape[1] = 2
# CASE65: saved.x.shape length = 2
# CASE65: saved.x.shape[0] = 8
# CASE65: saved.x.shape[1] = 4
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
