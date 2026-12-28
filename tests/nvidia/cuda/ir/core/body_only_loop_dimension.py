# RUN: not tilefoundry analyze %s:_LoopOnly 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s:_LoopOnly --dim loop_ctx=8 | filecheck %s --check-prefix=SHORT
# RUN: tilefoundry analyze %s:_LoopOnly --dim loop_ctx=512 | filecheck %s --check-prefix=LONG

# UNBOUND: loop_ctx is declared as [1, 4096]; bind it with --dim loop_ctx=EXTENT

# SHORT: x: Tensor[(8,), "f32"]
# SHORT-NEXT: ) -> Tensor[(8,), "f32"]:
# SHORT: for _ in range(8):

# LONG: x: Tensor[(8,), "f32"]
# LONG-NEXT: ) -> Tensor[(8,), "f32"]:
# LONG: for _ in range(512):

"""A loop that scans a context length the signature never mentions."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_LOOP_CTX = DimVar("loop_ctx", 1, 4096)


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class _LoopOnly:
    """A context length that appears nowhere in the signature.

    The loop scans it. Nothing about the parameters or the return says how long
    it is, which is what makes this the case a signature-driven rebuild misses.
    """

    @func
    def main(x: Tensor[(8,), "f32"]):
        total = tf.zeros(Tensor[(8,), "f32"])
        for _ in range(_LOOP_CTX):
            total = tf.add(total, x)
        return total
