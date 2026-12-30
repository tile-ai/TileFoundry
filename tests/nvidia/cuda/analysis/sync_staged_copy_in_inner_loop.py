# REQUIRES: sm89
# RUN: roundtrip %s:CopyInInnerLoop
# RUN: emit %s:CopyInInnerLoop | filecheck %s --check-prefix=INDEX
# RUN: tilefoundry schedule finalize %s:CopyInInnerLoop %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# INDEX: ring_stages_{{[0-9]+}}[(i_{{[0-9]+}} % 3)]
# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC0:    def rows({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(("thread",), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for i in range(0, 4, 1):
# SYNC0:                    with [[MESH0]][:1] as scope_1:
# SYNC0:                        for _ in range(0, 2, 1):
# SYNC0:                            T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

"""CopyInInnerLoop staged-ring synchronization and execution contracts."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyInInnerLoop:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        for _ in range(2):
                            ring = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((ring, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
