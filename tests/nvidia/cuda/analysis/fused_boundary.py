# RUN: analyze %s:FusedBoundary.root --cli-source %s:FusedBoundary.root | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:FusedBoundary.stage --cli-source %s:FusedBoundary.stage | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:Inner.run --cli-source %s:Inner.run | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: analyze %s:Inner.scale --cli-source %s:Inner.scale | filecheck %s --check-prefix=CASE3 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 48
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 32
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "smem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 64
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "rmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 32
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3: allocation_over_bound = []
# CASE3-NOT: allocation_over_bound{{.*}}
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE3: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "rmem"
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 256
# CASE3-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE3-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Three call edges share one recursively matched boundary contract."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8), Topology("thread", 32)),
)
class Inner:
    mesh = Mesh(("cta",), (8,), names=("b",))

    @func
    def scale(
        x: Tensor[(8, 8), "bf16", None, "rmem"],
        w: Tensor[(8, 8), "bf16", None, "umat"],
    ):
        with mesh:
            return tf.mul(x, w)

    @func
    def run(x: Tensor[(8, 8 @ mesh.b), "bf16", "rmem"]):
        with mesh:
            return scale(x, x)


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8), Topology("thread", 32)),
)
class FusedBoundary:
    mesh = Mesh(("cta",), (8,), names=("b",))

    inner = Inner

    @func
    def stage(x: Tensor[(8 @ mesh.b, 8), "f32", "smem"]):
        with mesh:
            with Mesh(("thread",), (32,), names=("t",)) as _t:
                return tf.add(x, x)

    @func
    def root(x: Tensor[(8, 8), "f32"]):
        with mesh:
            a = tf.reshard(x, (8 @ mesh.b, 8), "smem")
            y = stage(a)
            b = tf.reshard(
                tf.cast(y, dtype="bf16"), (8, 8 @ mesh.b), "rmem"
            )
            z = inner(b)
            return tf.reshard(tf.cast(z, dtype="f32"), (8, 8), "gmem")
