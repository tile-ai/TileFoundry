# RUN: roundtrip %s:LoopTimeline.contiguous
# RUN: tilefoundry analyze %s:LoopTimeline.contiguous %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:LoopTimeline.separated %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:LoopTimeline.single %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0: $.functions[0].calls length = 2
# CASE0: $.functions[0].calls[0].performance keys = ["timeline"]
# CASE0: $.functions[0].calls[0].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE0: $.functions[0].calls[0].performance.timeline.end_ns = 23
# CASE0: $.functions[0].calls[0].performance.timeline.start_ns = 0
# CASE0: $.functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE0: $.functions[0].calls[0].performance.timeline.trips = 6
# CASE0: $.functions[0].calls[1].performance keys = ["timeline"]
# CASE0: $.functions[0].calls[1].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE0: $.functions[0].calls[1].performance.timeline.end_ns = 161
# CASE0: $.functions[0].calls[1].performance.timeline.start_ns = 138
# CASE0: $.functions[0].calls[1].performance.timeline.stride_ns = 0
# CASE0: $.functions[0].calls[1].performance.timeline.trips = 1
# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE0: $.functions[0].function_records.performance.timeline.end_ns = 161
# CASE0: $.functions[0].function_records.performance.timeline.start_ns = 0
# CASE0: $.functions[0].function_records.performance.timeline.stride_ns = 0
# CASE0: $.functions[0].function_records.performance.timeline.trips = 1

# CASE1: $.functions[0].calls length = 3
# CASE1: $.functions[0].calls[0].performance keys = ["timeline"]
# CASE1: $.functions[0].calls[0].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE1: $.functions[0].calls[0].performance.timeline.end_ns = 23
# CASE1: $.functions[0].calls[0].performance.timeline.start_ns = 0
# CASE1: $.functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE1: $.functions[0].calls[0].performance.timeline.trips = 3
# CASE1: $.functions[0].calls[1].performance keys = ["timeline"]
# CASE1: $.functions[0].calls[1].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE1: $.functions[0].calls[1].performance.timeline.end_ns = 92
# CASE1: $.functions[0].calls[1].performance.timeline.start_ns = 69
# CASE1: $.functions[0].calls[1].performance.timeline.stride_ns = 92
# CASE1: $.functions[0].calls[1].performance.timeline.trips = 2
# CASE1: $.functions[0].calls[2].performance keys = ["timeline"]
# CASE1: $.functions[0].calls[2].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE1: $.functions[0].calls[2].performance.timeline.end_ns = 207
# CASE1: $.functions[0].calls[2].performance.timeline.start_ns = 184
# CASE1: $.functions[0].calls[2].performance.timeline.stride_ns = 0
# CASE1: $.functions[0].calls[2].performance.timeline.trips = 1
# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1536
# CASE1: $.functions[0].function_records.performance.timeline.end_ns = 207
# CASE1: $.functions[0].function_records.performance.timeline.start_ns = 0
# CASE1: $.functions[0].function_records.performance.timeline.stride_ns = 0
# CASE1: $.functions[0].function_records.performance.timeline.trips = 1

# CASE2: $.functions[0].calls length = 2
# CASE2: $.functions[0].calls[0].performance keys = ["timeline"]
# CASE2: $.functions[0].calls[0].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE2: $.functions[0].calls[0].performance.timeline.end_ns = 23
# CASE2: $.functions[0].calls[0].performance.timeline.start_ns = 0
# CASE2: $.functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE2: $.functions[0].calls[0].performance.timeline.trips = 3
# CASE2: $.functions[0].calls[1].performance keys = ["timeline"]
# CASE2: $.functions[0].calls[1].performance.timeline keys = ["end_ns", "start_ns", "stride_ns", "trips"]
# CASE2: $.functions[0].calls[1].performance.timeline.end_ns = 92
# CASE2: $.functions[0].calls[1].performance.timeline.start_ns = 69
# CASE2: $.functions[0].calls[1].performance.timeline.stride_ns = 0
# CASE2: $.functions[0].calls[1].performance.timeline.trips = 1
# CASE2: $.functions[0].function_records.memory.peaks length = 1
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE2: $.functions[0].function_records.performance.timeline.end_ns = 92
# CASE2: $.functions[0].function_records.performance.timeline.start_ns = 0
# CASE2: $.functions[0].function_records.performance.timeline.stride_ns = 0
# CASE2: $.functions[0].function_records.performance.timeline.trips = 1

"""Serial loops followed by a consumer of their result."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="single",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class LoopTimeline:
    @func
    def single(x: Tensor[(8, 16), "f32"]):
        for _ in range(3):
            x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def contiguous(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def separated(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
            x = tf.mul(x, x)
        return tf.mul(x, x)
