# REQUIRES: sm89
# RUN: execute %s:Sm89RowWindows %s:ReferenceRowWindows
# RUN: tilefoundry schedule finalize %s:RowWindows %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 8),), layout=(8,), names=("row",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    (Topology("thread", 8),), layout=((1,), (1,)), names=("writer",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                ) as threads_2:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}

"""Each of 8 threads lands its own row of x through cp.async, then reads one column in halves.

Thread r copies row r only, so no two threads write the same bytes; reading column r
crosses threads, so it needs the wait and the barrier the sync plan adds.
"""

from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 8)),
)
class RowWindows:
    @func
    def gemm(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(8,), names=("row",)) as threads:
                r = threads.row
                stage = tf.empty(Tensor[(8, 8), "f32", Layout((8, 8), (8, 1)), "smem"])
                landed = tf.schedule((x[r : r + 1, :], stage[r : r + 1, :]), op=T.copy_async())
                staged = tf.insert_slice(stage, landed, (r, 0))
                out = tf.zeros(Tensor[(8, 8), "f32"])
                for h in range(2):
                    half = tf.schedule(
                        (
                            staged[h * 4 : h * 4 + 4, r : r + 1],
                            tf.empty(Tensor[(4, 1), "f32", (4, 1) @ {_cta.block @ V(), threads.row @ V()}, "rmem"]),
                        ),
                        op=T.copy(),
                    )
                    out = tf.insert_slice(out, half, (h * 4, r))
                return out


Sm89RowWindows = _replace_target(RowWindows, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceRowWindows:
    @func
    def run(x: Tensor[(8, 8), "f32"]):
        return x
