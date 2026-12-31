# RUN: roundtrip %s:TupleElementTwoCalls
# RUN: tilefoundry analyze %s:TupleElementTwoCalls %t.json --memory --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CHECK: $.functions[0].function_records.memory.peaks[0].peak_bytes = 96
# CHECK: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 48
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.read = 48
# CHECK: $.functions[0].function_records.memory.traffic.gmem.total.write = 48

"""A callee two calls down reads one element of a tuple it builds from a reshaped argument.

``top -> mid -> inner``: ``mid`` passes ``inner`` a reshape of its parameter, and
``inner`` returns ``t[0] * 2.0`` for ``t = (x, x)``. Its accesses land on the root of
``flat`` and must keep the reshape's view when they are carried up a second call.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="top", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
class TupleElementTwoCalls:
    @func
    def inner(x: Tensor[(4, 3), "f32"]):
        t = (x, x)
        return t[0] * 2.0

    @func
    def mid(flat: Tensor[(12,), "f32"]):
        return inner(tf.reshape(flat, new_shape=(4, 3)))

    @func
    def top(flat: Tensor[(12,), "f32"]):
        return mid(flat)
