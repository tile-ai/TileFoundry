# RUN: roundtrip %s:TmaScratchInCallee
# RUN: tilefoundry analyze %s:TmaScratchInCallee %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaScratchInCallee %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 512
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[0].memory.peaks[1].peak_bytes = 512
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 512

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:TmaScratchInCallee %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}the call to 'round_trip' and the call to 'round_trip' may reach one global

"""Four CTAs call a retained callee that round-trips a tile through its own global scratch.

The callee stores the tile into the scratch through a tensor map and reads it
back into registers, so no argument or result of the call names the scratch.
Every CTA writes the one scratch.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = 32
COLS = 8
CTAS = 4


@module(
    entry="kernel",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS), Topology("thread", 32)),
)
class TmaScratchInCallee:
    @func
    def round_trip(
        x: Tensor[(ROWS, COLS), "bf16"],
    ) -> Tensor[(ROWS, COLS), "bf16", (ROWS, COLS), "rmem"]:
        with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
            staged = tf.schedule(
                (x, tf.empty(Tensor[(ROWS, COLS), "bf16", (ROWS, COLS), "smem"])),
                op=T.copy_async_tensor(),
            )
            scratch = tf.schedule(
                (staged, tf.empty(Tensor[(ROWS, COLS), "bf16"])), op=T.copy_async_tensor()
            )
            return tf.schedule(
                (scratch, tf.empty(Tensor[(ROWS, COLS), "bf16", (ROWS, COLS), "rmem"])),
                op=T.copy(),
            )

    @func
    def kernel(x: Tensor[(ROWS, COLS), "bf16"]) -> Tensor[(CTAS * ROWS, COLS), "bf16"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            out = tf.empty(Tensor[(CTAS * ROWS, COLS), "bf16"])
            tile = round_trip(x)
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                stored = tf.schedule(
                    (tile, tf.empty(Tensor[(ROWS, COLS), "bf16", (ROWS, COLS)])), op=T.copy()
                )
                out = tf.insert_slice(out, stored, (cta.block * ROWS, 0))
            return out
