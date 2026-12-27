# RUN: lower %s:CapturedInsertUpdate | filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                for r in range(0, 2, 1):
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with [[MESH0]][:1] as scope_1:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])

"""Write a scheduled row captured by a nested scope into its carried tile.

Allocation binds the indexed copy to the tile's destination window. Lowering
uses that decision at the producer, before entering the capturing scope.
"""

from tilefoundry import func, module
from tilefoundry.dsl import Mesh, T, Tensor, Topology, tf
from tilefoundry.ir import types
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class CapturedInsertUpdate:
    @func
    def gemm(
        x: Tensor[(4, 4), "bf16"], idx: Tensor[(2,), "i64"]
    ) -> Tensor[(2, 4), "bf16", "smem"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                tile = tf.zeros(Tensor[(2, 4), "bf16", types.Layout((2, 4), (4, 1)), "smem"])
                for r in range(2):
                    row_dst = tf.empty(
                        Tensor[
                            (1, 4), "bf16",
                            (1, 4),
                            "smem",
                        ],
                    )
                    with threads[0:1] as _writer:
                        row = tf.schedule(
                            (x, row_dst, idx[r : r + 1]),
                            op=T.copy_async(fill=0),
                        )
                    with threads[:] as _carry:
                        tile = tf.insert_slice(tile, row, (r, 0))
                result = tile
        return result
