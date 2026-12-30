# RUN: roundtrip %s:TmaStoreNeighborExchange
# RUN: tilefoundry analyze %s:TmaStoreNeighborExchange %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaStoreNeighborExchange %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:TmaStoreNeighborExchange %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}CopyAsyncTensor dst and InsertSlice update reach one global element

"""Four CTAs each store a row window through a tensor map and copy out their neighbour's.

Every CTA stores its own window of a global exchange buffer, then copies the
next CTA's window into its output rows; nothing orders that read after the
other CTA's store.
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
class TmaStoreNeighborExchange:
    @func
    def store(x: Tensor[(CTAS * ROWS, COLS), "f32"]) -> Tensor[(CTAS * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                row = cta.block * ROWS
                staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {cta.block @ V()}, "smem"])
                staged = tf.schedule(
                    (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                )
                tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                exchange = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                exchange = tf.insert_slice(exchange, tile, (row, 0))
                neighbor = ((cta.block + 1) % CTAS) * ROWS
                out = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                return tf.insert_slice(out, exchange[neighbor:neighbor + ROWS, :], (row, 0))
