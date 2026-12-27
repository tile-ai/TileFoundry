# RUN: analyze %s:DataStart.probe --cli-source %s:DataStart.probe | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:MeshStart.probe --cli-source %s:MeshStart.probe | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 256
# CASE0: functions[0].function_records.memory.footprint.precision = "upper_bound"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 3104
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 8
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 256
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.traffic.gmem.per_unit[0].read = 520
# CASE0: functions[0].function_records.memory.traffic.gmem.total.read = 2080

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 1024
# CASE1: functions[0].function_records.memory.footprint.precision = "exact"
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 3104
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 256
# CASE1-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.traffic.gmem.per_unit[0].read = 512
# CASE1: functions[0].function_records.memory.traffic.gmem.total.read = 2048

"""Minimal: a CTA reads a window whose start is a value loaded from a tensor."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N, W, D, C = 64, 8, 16, 4


@module(
    entry="probe",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", C),),
)
class DataStart:
    @func
    def probe(x: Tensor[(N, D), "bf16"], starts: Tensor[(C,), "i64"]) -> Tensor[(C, W, D), "bf16"]:
        with Mesh(("cta",), layout=(C,), names=("c",)) as cta:
            start = tf.reshard(tf.reshape(starts[cta.c : cta.c + 1], new_shape=()), (), "rmem")
            tile = tf.reshard(x[start : start + W, :], (W, D), "smem")
            out = tf.zeros(Tensor[(C, W, D), "bf16"])
            back = tf.reshard(tf.reshape(tile, new_shape=(1, W, D)), (1, W, D), "gmem")
            return tf.insert_slice(out, back, (cta.c, 0, 0))


@module(
    entry="probe",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", C),),
)
class MeshStart:
    @func
    def probe(x: Tensor[(N, D), "bf16"], starts: Tensor[(C,), "i64"]) -> Tensor[(C, W, D), "bf16"]:
        with Mesh(("cta",), layout=(C,), names=("c",)) as cta:
            tile = tf.reshard(x[cta.c * W : cta.c * W + W, :], (W, D), "smem")
            out = tf.zeros(Tensor[(C, W, D), "bf16"])
            back = tf.reshard(tf.reshape(tile, new_shape=(1, W, D)), (1, W, D), "gmem")
            return tf.insert_slice(out, back, (cta.c, 0, 0))
