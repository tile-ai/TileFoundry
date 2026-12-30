# TP: $.functions[0].calls[0].memory.buffer_bytes = 128
# TP: $.functions[0].calls[0].memory.communication.gpu.total.read = 128
# TP: $.functions[0].calls[0].memory.communication.gpu.total.write = 128
# TP: $.functions[0].function_records.memory.peaks[0].peak_bytes = 256

# RUN: roundtrip %s:TransposeShard.transpose_shard
# RUN: tilefoundry analyze %s:TransposeShard.transpose_shard %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=TP --match-full-lines
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 256

"""A row-to-column ownership change across two cards.

Each card's global memory is its own, so a Split over cards is private and the
transpose moves every element a card does not keep to the card that owns it:
the result is a new buffer, and the move is communication.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

GPUS, CTAS, R, C = 2, 4, 8, 8
GPU, CTA = Topology("gpu", GPUS), Topology("cta", CTAS)


HELD_BYTES = R * C * 4 // GPUS
SENT_BYTES = HELD_BYTES - HELD_BYTES // GPUS


@module(
    entry="transpose_shard",
    target=cuda.Target("nvidia.h200_sxm", device_count=GPUS),
    topologies=(GPU, CTA),
)
class TransposeShard:
    """One card's rows become one card's columns, so most of its share leaves."""

    gpu = Mesh(("gpu",), (GPUS,), names=("g",))

    @func
    def transpose_shard(
        x: Tensor[(R, C), "f32", (GPUS @ gpu.g, R // GPUS, C)],
    ) -> Tensor[(R, C), "f32", (R, GPUS @ gpu.g, C // GPUS)]:
        with Mesh(("gpu",), layout=(GPUS,), names=("g",)) as g:
            return tf.reshard(x, (R, C @ g.g), "gmem")
