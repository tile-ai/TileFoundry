# RUN: analyze %s:LoopTimeline.contiguous --cli-source %s:LoopTimeline.contiguous | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:LoopTimeline.separated --cli-source %s:LoopTimeline.separated | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:LoopTimeline.single --cli-source %s:LoopTimeline.single | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].calls{{.*}}
# CASE0: functions[0].calls[0]["compute-cost"].flops.f32.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.total = {{.*}}
# CASE0-NEXT: functions[0].calls[0]["compute-cost"].other_ops = {{.*}}
# CASE0-NEXT: functions[0].calls[0]["compute-cost"].precision = {{.*}}
# CASE0-NEXT: functions[0].calls[0]["compute-cost"].topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.buffer_bytes = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.communication = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.total = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.total = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.footprint.precision = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.offsets[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[0].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[0].name = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[0].read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[0].type = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[0].write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[1].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[1].name = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[1].read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[1].type = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[1].write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[2].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[2].name = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[2].read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[2].type = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.operands[2].write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.total.read = {{.*}}
# CASE0-NEXT: functions[0].calls[0].memory.traffic.gmem.total.write = {{.*}}
# CASE0-NEXT: functions[0].calls[0].performance.timeline.end_ns = 23
# CASE0-NEXT: functions[0].calls[0].performance.timeline.start_ns = 0
# CASE0-NEXT: functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE0-NEXT: functions[0].calls[0].performance.timeline.trips = 6
# CASE0-NEXT: functions[0].calls[0].roofline.bound_by = {{.*}}
# CASE0-NEXT: functions[0].calls[0].roofline.communication_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[0].roofline.compute_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[0].roofline.ideal_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[0].roofline.memory_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[0].value = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.total = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].other_ops = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].precision = {{.*}}
# CASE0-NEXT: functions[0].calls[1]["compute-cost"].topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.buffer_bytes = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.communication = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers.v3.gmem.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers.v3.gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers.v3.gmem.total = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.logical = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.per_unit = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.total = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.footprint.precision = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.offsets[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[0].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[0].name = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[0].read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[0].type = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[0].write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[1].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[1].name = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[1].read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[1].type = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[1].write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[2].arg = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[2].name = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[2].read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[2].type = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.operands[2].write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.topologies[0] = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.total.read = {{.*}}
# CASE0-NEXT: functions[0].calls[1].memory.traffic.gmem.total.write = {{.*}}
# CASE0-NEXT: functions[0].calls[1].performance.timeline.end_ns = 161
# CASE0-NEXT: functions[0].calls[1].performance.timeline.start_ns = 138
# CASE0-NEXT: functions[0].calls[1].performance.timeline.stride_ns = 0
# CASE0-NEXT: functions[0].calls[1].performance.timeline.trips = 1
# CASE0-NEXT: functions[0].calls[1].roofline.bound_by = {{.*}}
# CASE0-NEXT: functions[0].calls[1].roofline.communication_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[1].roofline.compute_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[1].roofline.ideal_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[1].roofline.memory_ns = {{.*}}
# CASE0-NEXT: functions[0].calls[1].value = {{.*}}
# CASE0-NOT: functions[0].calls{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.performance.timeline.end_ns = 161
# CASE0: functions[0].function_records.performance.timeline.start_ns = 0
# CASE0: functions[0].function_records.performance.timeline.stride_ns = 0
# CASE0: functions[0].function_records.performance.timeline.trips = 1

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].calls{{.*}}
# CASE1: functions[0].calls[0]["compute-cost"].flops.f32.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.total = {{.*}}
# CASE1-NEXT: functions[0].calls[0]["compute-cost"].other_ops = {{.*}}
# CASE1-NEXT: functions[0].calls[0]["compute-cost"].precision = {{.*}}
# CASE1-NEXT: functions[0].calls[0]["compute-cost"].topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.buffer_bytes = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers["x:10"].gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.footprint.precision = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.offsets[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[0].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[0].name = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[0].type = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[1].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[1].name = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[1].read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[1].type = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[1].write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[2].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[2].name = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[2].read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[2].type = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.operands[2].write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.total.read = {{.*}}
# CASE1-NEXT: functions[0].calls[0].memory.traffic.gmem.total.write = {{.*}}
# CASE1-NEXT: functions[0].calls[0].performance.timeline.end_ns = 23
# CASE1-NEXT: functions[0].calls[0].performance.timeline.start_ns = 0
# CASE1-NEXT: functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE1-NEXT: functions[0].calls[0].performance.timeline.trips = 3
# CASE1-NEXT: functions[0].calls[0].roofline.bound_by = {{.*}}
# CASE1-NEXT: functions[0].calls[0].roofline.communication_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[0].roofline.compute_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[0].roofline.ideal_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[0].roofline.memory_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[0].value = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.total = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].other_ops = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].precision = {{.*}}
# CASE1-NEXT: functions[0].calls[1]["compute-cost"].topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.buffer_bytes = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers["x:10"].gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers["x:10"].gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers["x:10"].gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers.x_3.gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers.x_3.gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.buffers.x_3.gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.footprint.precision = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.offsets[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[0].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[0].name = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[0].type = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[1].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[1].name = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[1].read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[1].type = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[1].write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[2].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[2].name = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[2].read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[2].type = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.operands[2].write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.total.read = {{.*}}
# CASE1-NEXT: functions[0].calls[1].memory.traffic.gmem.total.write = {{.*}}
# CASE1-NEXT: functions[0].calls[1].performance.timeline.end_ns = 92
# CASE1-NEXT: functions[0].calls[1].performance.timeline.start_ns = 69
# CASE1-NEXT: functions[0].calls[1].performance.timeline.stride_ns = 92
# CASE1-NEXT: functions[0].calls[1].performance.timeline.trips = 2
# CASE1-NEXT: functions[0].calls[1].roofline.bound_by = {{.*}}
# CASE1-NEXT: functions[0].calls[1].roofline.communication_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[1].roofline.compute_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[1].roofline.ideal_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[1].roofline.memory_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[1].value = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].flops.f32.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].flops.f32.total = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].other_ops = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].precision = {{.*}}
# CASE1-NEXT: functions[0].calls[2]["compute-cost"].topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.buffer_bytes = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.communication = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers.v4.gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers.v4.gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers.v4.gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers["x:9"].gmem.logical = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers["x:9"].gmem.per_unit = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.buffers["x:9"].gmem.total = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.footprint.precision = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.offsets[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[0].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[0].name = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[0].type = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[1].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[1].name = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[1].read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[1].type = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[1].write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[2].arg = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[2].name = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[2].read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[2].type = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.operands[2].write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.topologies[0] = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.logical.read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.logical.write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.total.read = {{.*}}
# CASE1-NEXT: functions[0].calls[2].memory.traffic.gmem.total.write = {{.*}}
# CASE1-NEXT: functions[0].calls[2].performance.timeline.end_ns = 207
# CASE1-NEXT: functions[0].calls[2].performance.timeline.start_ns = 184
# CASE1-NEXT: functions[0].calls[2].performance.timeline.stride_ns = 0
# CASE1-NEXT: functions[0].calls[2].performance.timeline.trips = 1
# CASE1-NEXT: functions[0].calls[2].roofline.bound_by = {{.*}}
# CASE1-NEXT: functions[0].calls[2].roofline.communication_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[2].roofline.compute_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[2].roofline.ideal_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[2].roofline.memory_ns = {{.*}}
# CASE1-NEXT: functions[0].calls[2].value = {{.*}}
# CASE1-NOT: functions[0].calls{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1536
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.performance.timeline.end_ns = 207
# CASE1: functions[0].function_records.performance.timeline.start_ns = 0
# CASE1: functions[0].function_records.performance.timeline.stride_ns = 0
# CASE1: functions[0].function_records.performance.timeline.trips = 1

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2-NOT: functions[0].calls{{.*}}
# CASE2: functions[0].calls[0]["compute-cost"].flops.f32.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[0]["compute-cost"].flops.f32.total = {{.*}}
# CASE2-NEXT: functions[0].calls[0]["compute-cost"].other_ops = {{.*}}
# CASE2-NEXT: functions[0].calls[0]["compute-cost"].precision = {{.*}}
# CASE2-NEXT: functions[0].calls[0]["compute-cost"].topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.buffer_bytes = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.communication = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers["x:9"].gmem.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers["x:9"].gmem.per_unit = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers["x:9"].gmem.total = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.per_unit = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.buffers.x_2.gmem.total = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.footprint.precision = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.offsets[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[0].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[0].name = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[0].read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[0].type = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[0].write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[1].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[1].name = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[1].read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[1].type = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[1].write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[2].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[2].name = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[2].read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[2].type = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.operands[2].write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.logical.write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.total.read = {{.*}}
# CASE2-NEXT: functions[0].calls[0].memory.traffic.gmem.total.write = {{.*}}
# CASE2-NEXT: functions[0].calls[0].performance.timeline.end_ns = 23
# CASE2-NEXT: functions[0].calls[0].performance.timeline.start_ns = 0
# CASE2-NEXT: functions[0].calls[0].performance.timeline.stride_ns = 23
# CASE2-NEXT: functions[0].calls[0].performance.timeline.trips = 3
# CASE2-NEXT: functions[0].calls[0].roofline.bound_by = {{.*}}
# CASE2-NEXT: functions[0].calls[0].roofline.communication_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[0].roofline.compute_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[0].roofline.ideal_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[0].roofline.memory_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[0].value = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.per_unit[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].flops.f32.total = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].other_ops = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].precision = {{.*}}
# CASE2-NEXT: functions[0].calls[1]["compute-cost"].topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.buffer_bytes = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.communication = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers.v2.gmem.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers.v2.gmem.per_unit = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers.v2.gmem.total = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.logical = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.per_unit = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.buffers["x:9"].gmem.total = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.footprint.precision = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.offsets[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[0].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[0].name = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[0].read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[0].type = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[0].write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[1].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[1].name = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[1].read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[1].type = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[1].write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[2].arg = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[2].name = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[2].read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[2].type = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.operands[2].write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.topologies[0] = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.logical.write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.total.read = {{.*}}
# CASE2-NEXT: functions[0].calls[1].memory.traffic.gmem.total.write = {{.*}}
# CASE2-NEXT: functions[0].calls[1].performance.timeline.end_ns = 92
# CASE2-NEXT: functions[0].calls[1].performance.timeline.start_ns = 69
# CASE2-NEXT: functions[0].calls[1].performance.timeline.stride_ns = 0
# CASE2-NEXT: functions[0].calls[1].performance.timeline.trips = 1
# CASE2-NEXT: functions[0].calls[1].roofline.bound_by = {{.*}}
# CASE2-NEXT: functions[0].calls[1].roofline.communication_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[1].roofline.compute_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[1].roofline.ideal_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[1].roofline.memory_ns = {{.*}}
# CASE2-NEXT: functions[0].calls[1].value = {{.*}}
# CASE2-NOT: functions[0].calls{{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.performance.timeline.end_ns = 92
# CASE2: functions[0].function_records.performance.timeline.start_ns = 0
# CASE2: functions[0].function_records.performance.timeline.stride_ns = 0
# CASE2: functions[0].function_records.performance.timeline.trips = 1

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
