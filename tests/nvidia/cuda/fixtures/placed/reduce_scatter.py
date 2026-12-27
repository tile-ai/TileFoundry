"""One ReduceScatter over the NVLink of eight GPUs."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=8)
gpu = Topology("gpu", 8)


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class ReduceScatter:
    mesh = Mesh((gpu,), Layout((8,)), ("g",))

    @func
    def run(x: Tensor[(1024, 128), "bf16", ShardLayout(Layout((1024, 128), (128, 1)), (Partial("sum"),), mesh), "gmem"]):
        with mesh:
            return tf.reshard(x, ShardLayout(Layout((8, 128, 128), (0, 128, 1)), (Split(0),), mesh), "gmem")
