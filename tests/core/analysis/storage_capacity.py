# RUN: roundtrip %s:PhysicalLayouts
# RUN: tilefoundry analyze %s:PhysicalLayouts %t.layouts.json --memory --json
# RUN: json_facts %t.layouts.json | filecheck %s --check-prefix=LAYOUT --match-full-lines
# RUN: not tilefoundry analyze %s:NegativeAddresses --memory 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: tilefoundry analyze %s:Sharded --memory --topology cta %t.cta.json --json
# RUN: json_facts %t.cta.json | filecheck %s --check-prefix=CTA --match-full-lines
# RUN: tilefoundry analyze %s:Sharded --memory --topology thread %t.thread.json --json
# RUN: json_facts %t.thread.json | filecheck %s --check-prefix=THREAD --match-full-lines

# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[0].binding = "stride_holes"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[0].bytes = 44
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[1].binding = "reversed"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[1].bytes = 16
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[2].binding = "positive_offset"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[2].bytes = 28
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[3].binding = "swizzle_span"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[3].bytes = 8192
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[4].binding = "swizzle_window"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[4].bytes = 2048
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[5].binding = "negative_swizzle_shift"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[5].bytes = 64
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[6].binding = "composed_strides"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[6].bytes = 76
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[7].binding = "nested_swizzle"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[7].bytes = 48
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[8].binding = "bool_bits"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[8].bytes = 3
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[9].binding = "palette4"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[9].bytes = 2
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[10].binding = "palette6"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[10].bytes = 3
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[11].binding = "palette8"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[11].bytes = 3
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[12].binding = "empty"
# LAYOUT-DAG: $.functions[0].function_records.memory.lifetimes[12].bytes = 0
# NEGATIVE: {{^}}tilefoundry: error: allocation: invalid physical address range [-3, 0]{{$}}
# CTA-DAG: $.functions[0].function_records.memory.lifetimes[0].binding = "x"
# CTA-DAG: $.functions[0].function_records.memory.lifetimes[0].bytes = 108
# THREAD-DAG: $.functions[0].function_records.memory.lifetimes[0].binding = "x"
# THREAD-DAG: $.functions[0].function_records.memory.lifetimes[0].bytes = 12

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("cta", 2), Topology("thread", 4))
_MESH = Mesh(_TOPOLOGIES, layout=(2, 4), names=("block", "lane"))


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class PhysicalLayouts:
    @func
    def run(
        stride_holes: Tensor[(2, 3), "f32", Layout((2, 3), (8, 1)), "smem"],
        reversed: Tensor[(4,), "f32", ComposedLayout(None, 3, Layout((4,), (-1,))), "smem"],
        positive_offset: Tensor[(4,), "bf16", ComposedLayout(None, 7, Layout((4,), (2,))), "smem"],
        swizzle_span: Tensor[
            (8, 8, 16), "bf16", ComposedLayout(Swizzle(3, 4, 3), 0, Layout(((8, 8), 16), ((512, 64), 1))), "smem"
        ],
        swizzle_window: Tensor[(2, 4), "bf16", ComposedLayout(Swizzle(3, 4, 3), 16, Layout((2, 4), (16, 1))), "smem"],
        negative_swizzle_shift: Tensor[(4,), "bf16", ComposedLayout(Swizzle(1, 1, -1), 0, Layout((4,), (8,))), "smem"],
        composed_strides: Tensor[(2,), "f32", ComposedLayout(Layout((4,), (3,)), 5, Layout((2,), (1,))), "smem"],
        nested_swizzle: Tensor[
            (3,), "bf16", ComposedLayout(ComposedLayout(Swizzle(1, 1, -1), 2, None), 1, Layout((3,), (8,))), "smem"
        ],
        bool_bits: Tensor[(3,), "bool", Layout((3,), (9,)), "smem"],
        palette4: Tensor[(3,), "f16p4", "smem"],
        palette6: Tensor[(3,), "f16p6", "smem"],
        palette8: Tensor[(3,), "f16p8", "smem"],
        empty: Tensor[(0, 4), "f32", "smem"],
    ):
        return (
            stride_holes, reversed, positive_offset, swizzle_span, swizzle_window,
            negative_swizzle_shift, composed_strides, nested_swizzle, bool_bits, palette4, palette6,
            palette8, empty,
        )


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class NegativeAddresses:
    @func
    def run(x: Tensor[(4,), "f32", Layout((4,), (-1,)), "smem"]):
        return x


@module(entry="run", target=_TARGET, topologies=_TOPOLOGIES)
class Sharded:
    @func
    def run(x: Tensor[(2, 4, 3), "f32", ShardLayout(Layout((2, 4, 3), (100, 8, 1)), (S(0), S(1)), _MESH), "smem"]):
        return x
