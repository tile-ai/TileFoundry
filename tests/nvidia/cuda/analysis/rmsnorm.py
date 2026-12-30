# RUN: tilefoundry analyze %s:RmsnormModule %t.closure.json --performance --json
# RUN: json_facts %t.closure.json | filecheck %s --check-prefix=UNION --match-full-lines
# UNION: $.executed length = 4
# UNION: $.executed[0] = "compute-cost"
# UNION: $.executed[1] = "memory"
# UNION: $.executed[2] = "roofline"
# UNION: $.executed[3] = "performance"
# UNION: $.requested length = 1
# UNION: $.requested[0] = "performance"

# RUN: tilefoundry analyze %s:RmsnormModule --memory | filecheck %s --check-prefix=STDOUT
# RUN: roundtrip %s:RmsnormModule | filecheck %s --check-prefix=TOPOLOGY

# STDOUT: # memory traffic=
# TOPOLOGY: topologies=(Topology("cta", 1), Topology("thread", 192),)

# RUN: roundtrip %s:RmsnormModule | filecheck %s --check-prefix=CANONICAL
# RUN: tilefoundry analyze %s:RmsnormModule | filecheck %s --check-prefix=TYPES

# CANONICAL-NOT: # Tensor[
# TYPES-NOT: {{^[ \t]*# Tensor\[}}
# TYPES: {{\S.*}} # Tensor[
# TYPES-NOT: {{^[ \t]*# Tensor\[}}

# RUN: tilefoundry analyze %s:RmsnormModule.rmsnorm %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 6144
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 12292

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
