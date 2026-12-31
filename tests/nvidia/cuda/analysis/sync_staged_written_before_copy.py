# REQUIRES: sm89
# RUN: roundtrip %s:WrittenBeforeCopy
# RUN: execute %s:WrittenBeforeCopy %s:ReferenceWrittenBeforeCopy
# RUN: tilefoundry schedule finalize %s:WrittenBeforeCopy %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC9 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC9-NOT:{{.*}}T.copy_async({{.*}}
# SYNC9-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC9:    def rows({{.*}}
# SYNC9:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC9:            with Mesh(("thread",), layout=(1,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC9:                for i in range(0, 4, 1):
# SYNC9:                    with [[MESH0]][:] as scope_1:
# SYNC9:                        T.copy_async({{.*}}
# SYNC9-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC9:                    T.cp_async_commit()
# SYNC9-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC9:                    T.cp_async_wait(n=0)
# SYNC9-NOT:{{.*}}T.copy_async({{.*}}
# SYNC9-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

"""WrittenBeforeCopy staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenBeforeCopy:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceWrittenBeforeCopy:
    @func
    def run(x: Tensor[(8, 8), "f32"]):
        return x
