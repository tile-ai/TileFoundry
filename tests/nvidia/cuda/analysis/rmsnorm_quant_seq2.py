# RUN: analyze %s:RmsnormQuantSeq2Module.rmsnorm_quant_seq_2 --details scopes | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: details["RmsnormQuantSeq2Module.rmsnorm_quant_seq_2"].last_used_at.a_reshaped = 21
# CASE0: functions[0].calls[0].memory.buffer_bytes = null
# CASE0: functions[0].calls[0].memory.offsets = []
# CASE0: functions[0].calls[10].memory.buffer_bytes = null
# CASE0: functions[0].calls[10].memory.offsets = []
# CASE0: functions[0].calls[10].value = "a_reshaped:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 9312
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 24584
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""A CTA-scoped two-row RMS norm followed by blockwise FP8 quantization."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rmsnorm_quant_seq_2",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 2 * 4 * 32)),
)
class RmsnormQuantSeq2Module:
    @func
    def rmsnorm_quant_seq_2(a: Tensor[(2, 1536), "bf16"]):
        with Mesh(("cta",), (1,), ("tile",)) as _cta:
            with Mesh(("thread",), (2, 4, 32), ("x", "y", "t")) as m:
                a_reg = tf.reshard(a, (2 @ m.x, 12 @ m.y, 128 @ m.t), "rmem")
                a_f32 = tf.cast(a_reg, "f32")
                a_sq = tf.square(a_f32)
                a_mean = tf.reshard(tf.reduce(a_sq, (-1,), True, ReduceKind.MEAN), (2 @ m.x, 1), "rmem")
                a_inv = tf.rsqrt(a_mean + 1e-6)
                a_norm_f32 = a_f32 * a_inv
                a_norm = tf.cast(a_norm_f32, "bf16")
                a_norm_f32_for_quant = tf.cast(a_norm, "f32")
                a_reshaped = tf.reshape(a_norm_f32_for_quant, (2, 12, 128))
                a_amax = tf.reshard(
                    tf.reduce(a_reshaped, (-1,), True, ReduceKind.ABS_MAX), (2 @ m.x, 12 @ m.y, 1), "rmem"
                )
                a_scale = a_amax * (0.002232142857142857)
                a_quant = tf.cast(tf.clamp(a_reshaped / a_scale, -448.0, 448.0), "fp8e4m3")
                return (
                    tf.reshard(a_quant, (2 @ m.x, 12 @ m.y, 128 @ m.t), "gmem"),
                    tf.reshard(a_scale, (2 @ m.x, 12 @ m.y), "gmem"),
                )
