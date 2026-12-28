# RUN: tilefoundry analyze %s:TmaStoreCtaWindows %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaStoreCtaWindows %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 16384

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:TmaStoreCtaWindows %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNCS
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: as_script %t.lowered.py > %t.reprinted.py
# RUN: diff %t.lowered.py %t.reprinted.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=STORAGE

# STORAGE: T.{{(tensor_view|alloc_tensor)}}(

# SYNCS-NOT: T.sync(
# SYNCS-COUNT-2: T.sync(
# SYNCS-NOT: T.sync(
# LAUNCH: launch(store,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=16392{{[,)]}}

"""Four CTAs each load and store their own row window through tensor maps."""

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
class TmaStoreCtaWindows:
    @func
    def store(x: Tensor[(CTAS * ROWS, COLS), "f32"]) -> Tensor[(CTAS * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                out = tf.empty(Tensor[(CTAS * ROWS, COLS), "f32"])
                for row in range(cta.block * ROWS, CTAS * ROWS, CTAS * ROWS):
                    staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {cta.block @ V()}, "smem"])
                    staged = tf.schedule(
                        (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                    )
                    tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                    tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                    out = tf.insert_slice(out, tile, (row, 0))
                return out
