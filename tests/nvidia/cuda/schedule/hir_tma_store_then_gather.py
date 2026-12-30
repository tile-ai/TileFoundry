# RUN: roundtrip %s:TmaStoreThenGather
# RUN: tilefoundry analyze %s:TmaStoreThenGather %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaStoreThenGather %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:TmaStoreThenGather %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}CopyAsyncTensor dst and CopyAsync src may reach one global element

"""Four CTAs store row windows through tensor maps, then gather rows that data chooses.

Every CTA stores its own window of a global table and then gathers rows of the
whole table by index. Which rows it reads is data, so the plan cannot prove it
avoids a window another CTA is still storing.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64
CTAS = 4


@module(
    entry="store",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS), Topology("thread", 32)),
)
class TmaStoreThenGather:
    @func
    def store(
        x: Tensor[(CTAS * ROWS, COLS), "f32"],
        idx: Tensor[(ROWS,), "i64"],
    ) -> Tensor[(CTAS * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                row = cta.block * ROWS
                staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {cta.block @ V()}, "smem"])
                staged = tf.schedule(
                    (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                )
                tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                table = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                table = tf.insert_slice(table, tile, (row, 0))
                picked_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS), "smem"])
                picked = tf.schedule((table, picked_dst, idx), op=T.copy_async(fill=0))
                out_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                out_tile = tf.schedule((picked, out_dst), op=T.copy_async_tensor())
                out = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                return tf.insert_slice(out, out_tile, (row, 0))
