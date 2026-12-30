# RUN: roundtrip %s:DerivedPrefill | filecheck %s --check-prefix=PRINT

# PRINT-DAG: prefill_n = DimVar("prefill_n", 1, 64)
# PRINT-DAG: topology_only = DimVar("topology_only", 1, 1024)
# PRINT-DAG: Topology("cta", ((prefill_n - 1) // 8) + 1)
# PRINT-DAG: Topology("thread", topology_only)
# PRINT-DAG: cta = Mesh((Topology("cta", ((prefill_n - 1) // 8) + 1),), layout=(((prefill_n - 1) // 8) + 1,), names=("tile",))
# PRINT-DAG: @ cta.tile, 8)]:

# RUN: tilefoundry analyze %s:DerivedPrefill.prefill %t.analysis1.json --compute-cost --memory --roofline --performance --json --dim topology_only=128 --dim prefill_n=64
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 288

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
