"""A split value resharded onto mesh slices that share a unit with its own."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=4)
gpu = Topology("gpu", 4)


@module(entry="run", target=target, topologies=(gpu,))
class SplitOverlap:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4 @ mesh[0:2].g, 8), "gmem"]):
        with mesh:
            return tf.reshard(x, (4 @ mesh[1:3].g, 8), "gmem")

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: Reshard: mesh slices that share some gpu units, but not all, cannot exchange a Split or Partial value; reshard it to Broadcast on its own units first, or move it to units it does not hold
# CHECK: at {{.*}}/reshard_split_overlapping_slices.py:[[# @LINE - 4]]:20
