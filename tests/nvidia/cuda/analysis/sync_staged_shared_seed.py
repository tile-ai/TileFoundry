# REQUIRES: sm89
# RUN: roundtrip %s:SharedSeed
# RUN: execute %s:SharedSeed %s:ReferenceSharedSeed
# RUN: tilefoundry schedule finalize %s:SharedSeed %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC4 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC4-NOT:{{.*}}T.cp_async_wait({{.*}}
# SYNC4:    def rows({{.*}}
# SYNC4:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC4:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC4:                with [[MESH0]][:1] as scope_1:
# SYNC4:                    T.copy({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.sync([[MESH0]])
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.copy({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.sync([[MESH0]])
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                with [[MESH0]][:1] as scope_2_2:
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.copy_async({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.cp_async_commit()
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                with [[MESH0]][:1] as scope_2_3:
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.copy_async({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.cp_async_commit()
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                for i in range(0, 4, 1):
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.cp_async_wait(n=1)
# SYNC4-NOT:{{.*}}T.cp_async_wait({{.*}}

"""SharedSeed staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SharedSeed:
    @func
    def rows(x: Tensor[(5, 8), "f32"]) -> Tensor[(5, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:1] as _seeder:
                    seed = tf.schedule((x[4:5, :], tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"])), op=T.copy())
                kept = tf.schedule((seed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                acc = tf.insert_slice(tf.zeros(Tensor[(5, 8), "f32", "rmem"]), kept, (4, 0))
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(5, 8), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceSharedSeed:
    @func
    def run(x: Tensor[(5, 8), "f32"]):
        return x
