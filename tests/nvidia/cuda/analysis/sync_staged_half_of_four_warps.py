# REQUIRES: sm89
# RUN: execute %s:HalfOfFourWarps %s:ReferenceHalfOfFourWarps
# RUN: tilefoundry schedule finalize %s:HalfOfFourWarps %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC1 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC1:    def rows({{.*}}
# SYNC1:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC1:            with Mesh((Topology("thread", 128),), layout=(128,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                with [[MESH0]][:64] as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                    with Mesh(
# SYNC1:                        (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1:                    ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                        with [[MESH2]][:1] as scope_3_2:
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with [[MESH3]][:1] as scope_3_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    for i in range(0, 4, 1):
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.cp_async_wait(n=1)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.sync([[MESH1]])
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        if i + 2 < 4:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                with [[MESH4]][:1] as scope_3_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                    T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.cp_async_commit()

"""HalfOfFourWarps staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 128)))
class HalfOfFourWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
                with threads[0:64] as _half:
                    acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                    for i in range(4):
                        ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                        with Mesh(("thread",), layout=(64,), names=("thread",)) as flat:
                            with flat[0:1] as _writer:
                                row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                        acc = tf.insert_slice(acc, held, (i, 0))
                    out = tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                return out


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceHalfOfFourWarps:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x
