"""A shared-memory parameter on a target that has shared memory."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
def fine(x: Tensor[(4,), "f32", None, "smem"]):
    return x

# RUN: roundtrip %s:fine | filecheck %s
# CHECK: @module(entry="fine", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
# CHECK: class fine:
# CHECK: @func
# CHECK: def fine(
# CHECK: x: Tensor[(4,), "f32", "smem"]
# CHECK: ) -> Tensor[(4,), "f32", "smem"]:
# CHECK: return x
