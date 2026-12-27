# RUN: analyze %s:Model.main --cli-source %s:Model.main | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 676
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 4
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""A CTA-sharded elementwise square for a CUDA target."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 168),))
class Model:
    @func
    def main(x: Tensor[(168,), "f32"]):
        with Mesh(("cta",), (168,), ("block",)) as cta:
            x_local = tf.reshard(x, (168 @ cta.block,), "rmem")
            squared = tf.square(x_local)
            return tf.reshard(squared, (168 @ cta.block,), "gmem")
