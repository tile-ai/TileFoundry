# RUN: analyze %s:GroupedPersistentStore --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: lower %s:GroupedPersistentStore --contracts > %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: execute %s:GroupedPersistentStore %s:Reference --reload
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD:    def store(
# GUARD-NEXT:        x: Tensor[{{(?:(?!Tensor\[).)*}}], out: Tensor[{{(?:(?!Tensor\[).)*}}], {{(?:(?!Tensor\[).)*}}
# GUARD:    def store_host({{.*}}):
# GUARD-NOT:{{.*}}T.cuda.tensor_map({{.*}}
# GUARD:        {{.*}} = T.cuda.tensor_map(x, layout=((64, 64), (1, 64)), {{.*}})
# GUARD-NOT:{{.*}}T.cuda.tensor_map({{.*}}
# GUARD:        {{.*}} = T.cuda.tensor_map(out, layout=((37056, 64), (1, 192)), {{.*}})
# GUARD-NOT:{{.*}}T.cuda.tensor_map({{.*}}

# SCHEDULE: details.candidates_available = false
# SCHEDULE: details.candidates_refusal = "source has no unscheduled candidate site"
# SCHEDULE: details.loop_reads_outside = true
# SCHEDULE: details.rmem_peaks = {}
# SCHEDULE: details.smem_peak = 16384

# LAUNCH: launch(store,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=16400{{[,)]}}

"""Persistent CTAs store output tiles in the grouped order of the schedule tutorial.

The window offsets divide by a product of constants. Each tile still lands in
its own window of the output, with no global scratch between them.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

ROWS = 64
COLS = 64
CTAS = 4
GM = 4
GN = 3
GROUP_M = 2


@module(
    entry="store",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", CTAS), Topology("thread", 64)),
)
class GroupedPersistentStore:
    @func
    def store(x: Tensor[(ROWS, COLS), "f32"]) -> Tensor[(GM * ROWS, GN * COLS), "f32"]:
        with Mesh(("cta",), layout=(CTAS,), names=("block",)) as cta:
            with Mesh(("thread",), layout=(2, 32), names=("warp", "lane")) as threads:
                out = tf.empty(Tensor[(GM * ROWS, GN * COLS), "f32"])
                for task in range(cta.block, GM * GN, CTAS):
                    g = task // (GN * GROUP_M)
                    bn = (task // GROUP_M) % GN
                    mi = task % GROUP_M
                    m = (g * GROUP_M + mi) * ROWS
                    n = bn * COLS
                    with threads[0, :32] as _loader:
                        staged_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS), "smem"])
                        staged = tf.schedule((x, staged_dst), op=T.copy_async_tensor())
                    with threads[1, :32] as _storer:
                        tile_dst = tf.empty(Tensor[(ROWS, COLS), "f32", (ROWS, COLS)])
                        tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                        out = tf.insert_slice(out, tile, (m, n))
                return out




@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(x: Tensor[(64, 64), "f32"]):
        wide = tf.concat((x, x, x), axis=1)
        return tf.concat((wide, wide, wide, wide), axis=0)
