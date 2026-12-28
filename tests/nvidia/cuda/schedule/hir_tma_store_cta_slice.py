# RUN: tilefoundry analyze %s:TmaStoreCtaSlice %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaStoreCtaSlice %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:TmaStoreCtaSlice %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNCS
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:TmaStoreCtaSlice %s:Reference --reload

# SYNCS-NOT: T.sync(
# SYNCS-COUNT-2: T.sync(
# SYNCS-NOT: T.sync(
# LAUNCH: launch(store,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=16392{{[,)]}}

"""Only the first two of four CTAs run a sliced mesh; each stores its own row window.

The slice keeps CTAs 2 and 3 out, so the two windows come from two CTAs alone.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64


@module(
    entry="store",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 4), Topology("thread", 32)),
)
class TmaStoreCtaSlice:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(4,), names=("block",)) as ctas:
            with ctas[:2] as first:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                    out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                    for row in range(first.block * ROWS, 2 * ROWS, 2 * ROWS):
                        staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {first.block @ V()}, "smem"])
                        staged = tf.schedule(
                            (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                        )
                        tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                        tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                        out = tf.insert_slice(out, tile, (row, 0))
                    return out




@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(x: Tensor[(128, 64), "f32"]):
        return x
