# RUN: roundtrip %s:TmaStoreRotatingWindows
# RUN: tilefoundry analyze %s:TmaStoreRotatingWindows %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaStoreRotatingWindows %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not tilefoundry schedule finalize %s:TmaStoreRotatingWindows %t.finalized1.py 2>&1 | filecheck %s --check-prefix=REFUSAL

# REFUSAL: {{^}}tilefoundry: error: {{.*}}CopyAsyncTensor dst and CopyAsyncTensor dst reach one global element

"""Four CTAs store rotating row windows: apart in each iteration, shared across iterations."""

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
class TmaStoreRotatingWindows:
    @func
    def store(x: Tensor[(ROWS, COLS), "f32"]) -> Tensor[(CTAS * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                out = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS), "smem"])
                staged = tf.schedule((x, staged_dst), op=T.copy_async_tensor())
                for turn in range(2):
                    row = (cta.block + turn) % CTAS * ROWS
                    tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                    tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                    out = tf.insert_slice(out, tile, (row, 0))
                return out
