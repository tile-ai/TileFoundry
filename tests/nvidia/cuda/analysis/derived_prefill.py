# RUN: roundtrip %s:DerivedPrefill | filecheck %s --check-prefix=PRINT

# PRINT-DAG: prefill_n = DimVar("prefill_n", 1, 64)
# PRINT-DAG: topology_only = DimVar("topology_only", 1, 1024)
# PRINT-DAG: Topology("cta", ((prefill_n - 1) // 8) + 1)
# PRINT-DAG: Topology("thread", topology_only)
# PRINT-DAG: cta = Mesh(("cta",), layout=(((prefill_n - 1) // 8) + 1,), names=("tile",))
# PRINT-DAG: @ cta.tile, 8)]:

# RUN: analyze %s:DerivedPrefill.prefill --dim prefill_n=64 --dim topology_only=128 --cli-source %s:DerivedPrefill.prefill | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 288
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

"""A placed prefill whose execution geometry derives from authored dimensions."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

PREFILL_N = DimVar("prefill_n", 1, 64)
TOPOLOGY_ONLY = DimVar("topology_only", 1, 1024)
PREFILL_TILES = ceildiv(PREFILL_N, 8)


@module(
    entry="prefill",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", PREFILL_TILES), Topology("thread", TOPOLOGY_ONLY)),
)
class DerivedPrefill:
    @func
    def prefill(
        x: Tensor[(PREFILL_TILES, 8), "f32"]
    ) -> Tensor[(PREFILL_TILES, 8), "f32"]:
        with Mesh(
            ("cta",), layout=(PREFILL_TILES,), names=("tile",)
        ) as cta:
            local = tf.reshard(
                x, (PREFILL_TILES @ cta.tile, 8), "gmem"
            )
            return tf.relu(local)
