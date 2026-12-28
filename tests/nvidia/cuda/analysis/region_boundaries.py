# REGION: $.functions[0].calls[1]["compute-cost"].flops.f32.total = 8
# REGION: $.functions[0].calls[3]["compute-cost"].flops.f32.total = 16
# REGION: $.functions[0].calls[8]["compute-cost"].flops.f32.total = 16
# REGION: $.functions[0].function_records["compute-cost"].flops.f32.per_unit[1] = 6
# REGION: $.functions[0].function_records["compute-cost"].flops.f32.total = 40
# REGION: $.functions[0].function_records.memory.traffic.gmem.total.read = 224
# REGION: $.functions[0].function_records.memory.traffic.gmem.total.write = 160
# REGION: $.functions[0].function_records.memory.traffic.rmem.total.read = 400
# REGION: $.functions[0].function_records.memory.traffic.rmem.total.write = 320
# REGION: $.functions[0].function_records.memory.traffic.smem.total.read = 0
# REGION: $.functions[0].function_records.memory.traffic.smem.total.write = 64

# RUN: roundtrip %s:RegionBoundaries | filecheck %s

# CHECK-LABEL: def run(
# CHECK: v2 = tf.reshard(
# CHECK: with Mesh(("cta",), layout=(2,), names=("c",))
# CHECK-NEXT: a = helper(x)
# CHECK-NEXT: b = tf.reshard(v2, layout=(8,), storage="smem")
# CHECK: with Mesh(("cta",), layout=(2,), names=("c2",))
# CHECK-NEXT: with Mesh(("thread",), layout=(4,), names=("t2",))
# CHECK-NEXT: held = tf.reshard(v2,

# RUN: tilefoundry analyze %s:RegionBoundaries.helper %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:RegionBoundaries.run %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: tilefoundry analyze %s:RegionBoundaries.run %t.thread.json --compute-cost --memory --topology thread --json
# RUN: json_facts %t.thread.json | filecheck %s --check-prefix=REGION --match-full-lines
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32

# CASE1: $.functions[0].function_records.memory.peaks length = 3
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 96
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32
# CASE1: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE1: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32

"""Every legal region-boundary shape in one program, priced and round-tripped."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class RegionBoundaries:
    @func
    def helper(x: Tensor[(8,), "f32"]):
        """A callee with its own thread region, called inside a CTA region."""
        with Mesh(("thread",), (4,), names=("t",)) as m:
            r = tf.reshard(x, (8 @ m.t,), "rmem")
            p = tf.reshard(r * 2.0, (8,), "gmem")
        return p

    @func
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (4,), names=("t",)) as m:
            r = tf.reshard(x, (8 @ m.t,), "rmem")
            v2 = tf.reshard(r * 2.0, (8,), "gmem")
        with Mesh(("cta",), (2,), names=("c",)) as _c:
            a = helper(x)
            t = v2
            b = tf.reshard(t, (8,), "smem")
        with Mesh(("cta",), (2,), names=("c2",)) as _c2:
            with Mesh(("thread",), (4,), names=("t2",)) as m2:
                held = tf.reshard(v2, (8 @ m2.t2,), "rmem")
                y = tf.reshard(held + 1.0, (8,), "gmem")
                return a, b, y
