# RUN: roundtrip %s:LoopCpAsync
# RUN: tilefoundry schedule finalize %s:LoopCpAsync %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*T\.(sync|cp_async_commit|cp_async_wait|wgmma_fence|wgmma_commit_group|wgmma_wait_group|fence_proxy_async)\(.*}}
# SYNC0:    def rows({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for _ in range(0, 2, 1):
# SYNC0:                    with [[MESH0]][:1] as scope_1:
# SYNC0:                        T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.copy({{.*}}

"""One thread lands a row through cp.async on each trip of a loop, and all threads read it after."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="rows",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class LoopCpAsync:
    @func
    def rows(x: Tensor[(1, 8), "f32"]) -> Tensor[(1, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                row = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"])
                for _ in range(2):
                    with threads[0:1] as _writer:
                        row = tf.schedule((x, row), op=T.copy_async())
                held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                return tf.schedule((held, tf.empty(Tensor[(1, 8), "f32"])), op=T.copy())
