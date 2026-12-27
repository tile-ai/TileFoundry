# RUN: analyze %s:RmsnormSeq2Module.rmsnorm_seq_2 --cli-source %s:RmsnormSeq2Module.rmsnorm_seq_2 | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 12288
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 24584
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""A CTA-scoped, thread-sharded RMS norm over two 1536-element rows."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rmsnorm_seq_2",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 2 * 4 * 32)),
)
class RmsnormSeq2Module:
    @func
    def rmsnorm_seq_2(a: Tensor[(2, 1536), "bf16"]):
        with Mesh(("cta",), (1,), ("tile",)) as _cta:
            with Mesh(("thread",), (2, 4, 32), ("x", "y", "t")) as m:
                a_reg = tf.reshard(a, (2 @ m.x, 12 @ m.y, 128 @ m.t), "rmem")
                a_f32 = tf.cast(a_reg, "f32")
                a_sq = tf.square(a_f32)
                a_mean = tf.reshard(tf.reduce(a_sq, (-1,), True, ReduceKind.MEAN), (2 @ m.x, 1), "rmem")
                a_inv = tf.rsqrt(a_mean + 1e-6)
                a_norm_f32 = a_f32 * a_inv
                a_norm = tf.cast(a_norm_f32, "bf16")
                return tf.reshard(a_norm, (2 @ m.x, 12 @ m.y, 128 @ m.t), "gmem")
