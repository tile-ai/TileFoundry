# REQUIRES: sm89
# RUN: roundtrip %s:TwoCopiesOneRing
# RUN: execute %s:TwoCopiesOneRing %s:ReferenceTwoCopiesOneRing
# RUN: tilefoundry schedule finalize %s:TwoCopiesOneRing %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC6 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC6-NOT:{{.*}}T.copy_async({{.*}}
# SYNC6-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC6:    def rows({{.*}}
# SYNC6:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC6:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC6:                for i in range(0, 4, 1):
# SYNC6:                    with [[MESH0]][:1] as scope_1:
# SYNC6:                        T.copy_async({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_commit()
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_wait(n=0)
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.sync([[MESH0]])
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.copy({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.sync([[MESH0]])
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    with [[MESH0]][:1] as scope_2:
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                        T.copy_async({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_commit()
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_wait(n=0)
# SYNC6-NOT:{{.*}}T.copy_async({{.*}}
# SYNC6-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

"""TwoCopiesOneRing staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class TwoCopiesOneRing:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                    with threads[0:1] as _lower:
                        lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy_async())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceTwoCopiesOneRing:
    @func
    def run(x: Tensor[(8, 8), "f32"]):
        return x
