# RUN: tilefoundry analyze %s:TmaLoadStridedCtaWindows %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:TmaLoadStridedCtaWindows %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 8192

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:TmaLoadStridedCtaWindows %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:TmaLoadStridedCtaWindows %s:Reference --reload

# LAUNCH: launch(copy,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=8200{{[,)]}}

"""Two CTAs each load their own row window of a strided input through a tensor map."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64
CTAS = 2
STRIDE = 128


@module(
    entry="copy",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS), Topology("thread", 32)),
)
class TmaLoadStridedCtaWindows:
    @func
    def copy(
        x: Tensor[(CTAS * ROWS, COLS), "bf16", Layout((CTAS * ROWS, COLS), (STRIDE, 1))],
    ) -> Tensor[(CTAS * ROWS, COLS), "bf16"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                out = tf.empty(Tensor[(CTAS * ROWS, COLS), "bf16"])
                for row in range(cta.block * ROWS, CTAS * ROWS, CTAS * ROWS):
                    staged_dst = tf.empty(Tensor[(ROWS, COLS), "bf16", (ROWS, COLS) @ {cta.block @ V()}, "smem"])
                    staged = tf.schedule(
                        (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                    )
                    tile_dst = tf.empty(Tensor[(ROWS, COLS), "bf16", (ROWS, COLS)])
                    tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                    out = tf.insert_slice(out, tile, (row, 0))
                return out




@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(x: Tensor[(128, 64), "bf16"]):
        return x
