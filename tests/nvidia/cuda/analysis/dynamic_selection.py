# RUN: roundtrip %s:DynamicSelection
# RUN: tilefoundry analyze %s:DynamicSelection %t.json --memory --json
# RUN: json_facts %t.json --key /functions/0 | filecheck %s --match-full-lines

# CHECK: $.calls[0].memory.buffer_bytes = 8
# CHECK: $.calls[0].memory.offsets[0] = 0
# CHECK: $.calls[0].value = "first:{{[0-9]+}}"
# CHECK: $.calls[1].memory.buffer_bytes = 8
# CHECK: $.calls[1].memory.offsets[0] = 16
# CHECK: $.calls[1].value = "second:{{[0-9]+}}"
# CHECK: $.calls[2].memory.buffer_bytes = null
# CHECK: $.calls[2].memory.offsets = []
# CHECK: $.calls[2].value = "selected:{{[0-9]+}}"
# CHECK: $.calls[3].memory.buffer_bytes = 8
# CHECK: $.calls[3].memory.offsets[0] = 32
# CHECK: $.calls[3].value = "result:{{[0-9]+}}"
# CHECK: $.function_records.memory.peaks[1].memory_level = "smem"
# CHECK: $.function_records.memory.peaks[1].peak_bytes = 40

"""A captured dynamic view pins both possible leaves without enabling reuse."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="choose",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class DynamicSelection:
    @func
    def choose(k: Tensor[(), "i32"]):
        with Mesh(("cta",), (1,), names=("block",)) as cta:
            first = tf.zeros(Tensor[(4,), "bf16", (4,), "smem"])
            second = tf.zeros(Tensor[(4,), "bf16", (4,), "smem"])
            choices = (first, second)
            selected = choices[k]
            with cta[:] as _inner:
                picked = selected
            result = tf.add(picked, picked)
            return result
