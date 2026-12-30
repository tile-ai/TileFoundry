# RUN: roundtrip %s:NestedParam
# RUN: tilefoundry analyze %s:NestedParam %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=TUPLE0 --match-full-lines
# RUN: tilefoundry analyze %s:FlatParam %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=TUPLE0 --match-full-lines

# RUN: tilefoundry analyze %s:NestedReturn %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=TUPLE1 --match-full-lines
# RUN: tilefoundry analyze %s:FlatReturn %t.analysis4.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis4.json | filecheck %s --check-prefix=TUPLE1 --match-full-lines

# RUN: tilefoundry analyze %s:NestedDeep %t.analysis5.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis5.json | filecheck %s --check-prefix=TUPLE2 --match-full-lines
# RUN: tilefoundry analyze %s:FlatDeep %t.analysis6.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis6.json | filecheck %s --check-prefix=TUPLE2 --match-full-lines

# TUPLE2: $.functions[0].function_records.memory.peaks length = 1
# TUPLE2: $.functions[0].function_records.memory.peaks[0] keys = ["capacity_bytes", "memory_level", "peak_bytes", "persistent_bytes"]
# TUPLE2: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 141000000000
# TUPLE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# TUPLE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 768
# TUPLE2: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 512
# TUPLE2: $.functions[0].totals.flops.f32 = 96
# TUPLE2: $.functions[0].totals.traffic.gmem.read = 768
# TUPLE2: $.functions[0].totals.traffic.gmem.write = 384

# TUPLE1: $.functions[0].function_records.memory.peaks length = 1
# TUPLE1: $.functions[0].function_records.memory.peaks[0] keys = ["capacity_bytes", "memory_level", "peak_bytes", "persistent_bytes"]
# TUPLE1: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 141000000000
# TUPLE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# TUPLE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 256
# TUPLE1: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 128
# TUPLE1: $.functions[0].totals.flops.f32 = 64
# TUPLE1: $.functions[0].totals.traffic.gmem.read = 512
# TUPLE1: $.functions[0].totals.traffic.gmem.write = 256

# TUPLE0: $.functions[0].function_records.memory.peaks length = 1
# TUPLE0: $.functions[0].function_records.memory.peaks[0] keys = ["capacity_bytes", "memory_level", "peak_bytes", "persistent_bytes"]
# TUPLE0: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 141000000000
# TUPLE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# TUPLE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 384
# TUPLE0: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 256
# TUPLE0: $.functions[0].totals.flops.f32 = 32
# TUPLE0: $.functions[0].totals.traffic.gmem.read = 256
# TUPLE0: $.functions[0].totals.traffic.gmem.write = 128

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 384

"""Tuples inside tuples, read one level at a time, beside the same programs with flat tuples.

NestedParam takes its tensors as Tuple[Tensor, Tuple[Tensor]] and picks the
inner tuple before its tensor. NestedReturn calls a function that returns
(out, (saved,)), the shape differentiate gives a forward with calls. NestedDeep
picks a tuple whose second field is a tuple again, so the picked value has more
leaves than fields. The Flat twins hold the same tensors in one level.
"""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm")


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedParam:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"]]]):
        inner = saved[1]
        return saved[0] * inner[0]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatParam:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]):
        return saved[0] * saved[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedReturn:
    @func
    def step(x: Tensor[(4, 8), "f32"]):
        out = x * x
        return out, (x,)

    @func
    def forward(x: Tensor[(4, 8), "f32"]):
        held = step(x)
        inner = held[1]
        return held[0] + inner[0]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatReturn:
    @func
    def step(x: Tensor[(4, 8), "f32"]):
        out = x * x
        return out, x

    @func
    def forward(x: Tensor[(4, 8), "f32"]):
        held = step(x)
        return held[0] + held[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedDeep:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]]]):
        inner = saved[1]
        deeper = inner[1]
        return saved[0] * inner[0] + deeper[0] * deeper[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatDeep:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]):
        return saved[0] * saved[1] + saved[2] * saved[3]
