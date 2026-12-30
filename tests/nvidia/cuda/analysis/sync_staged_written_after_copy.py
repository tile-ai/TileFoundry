# REQUIRES: sm89
# RUN: roundtrip %s:ReferenceWrittenAfterCopy
# RUN: execute %s:WrittenAfterCopy %s:ReferenceWrittenAfterCopy
# RUN: tilefoundry schedule finalize %s:WrittenAfterCopy %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC8 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC8:    def rows({{.*}}
# SYNC8:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC8:            with Mesh(("thread",), layout=(1,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC8:                with [[MESH0]][:] as scope_1_2:
# SYNC8:                    T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                T.cp_async_commit()
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                with [[MESH0]][:] as scope_1_3:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                T.cp_async_commit()
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                for i in range(0, 4, 1):
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.cp_async_wait(n=1)
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    if i + 2 < 4:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                        with [[MESH0]][:] as scope_1_1:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                            T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.cp_async_commit()

"""WrittenAfterCopy staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenAfterCopy:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[3 - i:4 - i, :], ring), op=T.copy_async())
                    fixed = tf.schedule((x[i:i + 1, :], row), op=T.copy())
                    held = tf.schedule((fixed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceWrittenAfterCopy:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x
