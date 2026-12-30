# REQUIRES: sm89
# RUN: roundtrip %s:TwoWarps
# RUN: tilefoundry schedule finalize %s:TwoWarps %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC7 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC7:    def rows({{.*}}
# SYNC7:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC7:            with Mesh(("thread",), layout=(64,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC7:                with [[MESH0]][:1] as scope_1_2:
# SYNC7:                    T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                T.cp_async_commit()
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                with [[MESH0]][:1] as scope_1_3:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                T.cp_async_commit()
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                for i in range(0, 4, 1):
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.cp_async_wait(n=1)
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.sync([[MESH0]])
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.copy({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    if i + 2 < 4:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                        with [[MESH0]][:1] as scope_1_1:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                            T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.cp_async_commit()

"""TwoWarps staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 64)))
class TwoWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(64,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
