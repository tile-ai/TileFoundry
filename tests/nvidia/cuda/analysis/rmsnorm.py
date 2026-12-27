# RUN: roundtrip %s:RmsnormModule | filecheck %s --check-prefix=TOPOLOGY

# TOPOLOGY: topologies=(Topology("cta", 1), Topology("thread", 192),)

# RUN: as_script %s:RmsnormModule | filecheck %s --check-prefix=CANONICAL
# RUN: tilefoundry analyze %s:RmsnormModule | filecheck %s --check-prefix=TYPES

# CANONICAL-NOT: # Tensor[
# TYPES-NOT: {{^[ \t]*# Tensor\[}}
# TYPES: {{\S.*}} # Tensor[
# TYPES-NOT: {{^[ \t]*# Tensor\[}}

# RUN: analyze %s:RmsnormModule.rmsnorm --cli-source %s:RmsnormModule.rmsnorm | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 6144
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 12292
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""A CTA-scoped, thread-sharded RMS norm over one 1536-element row."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rmsnorm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 6 * 32)),
)
class RmsnormModule:
    @func
    def rmsnorm(a: Tensor[(1, 1536), "bf16"]):
        with Mesh(("cta",), (1,), ("tile",)) as _cta:
            with Mesh(("thread",), (6, 32), ("w", "t")) as m:
                a_reg = tf.reshard(a, (1, 1536 @ (m.w, m.t)), "rmem")
                a_f32 = tf.cast(a_reg, "f32")
                a_sq = tf.square(a_f32)
                a_mean = tf.reshard(tf.reduce(a_sq, (-1,), True, ReduceKind.MEAN), (1, 1), "rmem")
                a_inv = tf.rsqrt(a_mean + 1e-6)
                a_norm_f32 = a_f32 * a_inv
                a_norm = tf.cast(a_norm_f32, "bf16")

                return tf.reshard(a_norm, (1, 1536 @ (m.w, m.t)), "gmem")
