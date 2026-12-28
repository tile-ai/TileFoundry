# RUN: analyze %s:TmaLoadStridedCtaWindows --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:TmaLoadStridedCtaWindows --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:TmaLoadStridedCtaWindows %s:Reference --reload

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 8192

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
