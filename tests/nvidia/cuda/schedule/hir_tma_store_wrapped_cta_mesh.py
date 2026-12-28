# RUN: analyze %s:TmaStoreWrappedCtaMesh --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: not lower %s:TmaStoreWrappedCtaMesh --contracts 2>&1 | filecheck %s --check-prefix=REFUSAL

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 16384

# REFUSAL: {{^}}Error: {{.*}}CopyAsyncTensor dst and CopyAsyncTensor dst reach one global element

"""Four CTAs run a two-CTA mesh, so CTAs 0 and 2, and 1 and 3, store the same row window.

A mesh smaller than its topology repeats: each CTA reads its coordinate modulo
the mesh, and no CTA is left out.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64


@module(
    entry="store",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 4), Topology("thread", 32)),
)
class TmaStoreWrappedCtaMesh:
    @func
    def store(x: Tensor[(2 * ROWS, COLS), "f32"]) -> Tensor[(2 * ROWS, COLS), "f32"]:
        with Mesh(("cta",), layout=(2,), names=("half",)) as cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _warp:
                out = tf.empty(Tensor[(2 * ROWS, COLS), "f32"])
                for row in range(cta.half * ROWS, 2 * ROWS, 2 * ROWS):
                    staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS) @ {cta.half @ V()}, "smem"])
                    staged = tf.schedule(
                        (x[row:row + ROWS, :], staged_dst), op=T.copy_async_tensor()
                    )
                    tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                    tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                    out = tf.insert_slice(out, tile, (row, 0))
                return out
