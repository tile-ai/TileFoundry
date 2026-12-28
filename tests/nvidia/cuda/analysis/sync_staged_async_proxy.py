# RUN: tilefoundry schedule finalize %s:TensorMapWrittenAfterCopy %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py
# RUN: tilefoundry schedule finalize %s:WgmmaReadsRings %t.finalized2.py
# RUN: filecheck %s --check-prefix=SYNC1 --strict-whitespace --match-full-lines --input-file %t.finalized2.py

# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC0:    def rows({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 128),), layout=(128,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with [[MESH0]][:32] as scope_1:
# SYNC0:                    for i in range(0, 4, 1):
# SYNC0:                        with Mesh(
# SYNC0:                            (Topology("thread", 128),), layout=(32,), names=("thread",)
# SYNC0:                        ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                            with [[MESH1]][:1] as scope_3:
# SYNC0:                                T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.cp_async_wait(n=0)
# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC1-NOT:{{.*}}T.copy_async({{.*}}
# SYNC1-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC1:    def gemm({{.*}}
# SYNC1:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC1:            with Mesh(
# SYNC1:                (Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4")
# SYNC1:            ) as scope:
# SYNC1:                for k in range(0, 64, 16):
# SYNC1:                    with Mesh(
# SYNC1:                        (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1:                    ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                        with [[MESH0]][:1] as scope_2:
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with [[MESH1]][:1] as scope_4:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_wait(n=0)
# SYNC1-NOT:{{.*}}T.copy_async({{.*}}
# SYNC1-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

"""Four warps staging through cp.async rings that an instruction on the async proxy also accesses.

``WgmmaReadsRings`` is ``wgmma_cp_async_loads.py`` on one warpgroup, its A and B copies each
alone in a region and the WGMMA reading the three-slot rings in the loop body itself.
``TensorMapWrittenAfterCopy`` is ``sync_staged_written_after_copy.py:WrittenAfterCopy`` on warp 0
of four, its row written over by a tensor map load, which one warp issues. In both, each copy
stays in place.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.h200_sxm")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 128))
K = 64
BK = 16


@module(entry="gemm", target=TARGET, topologies=TOPOLOGIES)
class WgmmaReadsRings:
    @func
    def gemm(a: Tensor[(64, K), "bf16"], b: Tensor[(K, 32), "bf16"]) -> Tensor[(64, 32), "bf16", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as threads:
                wgmma = T.cuda.sm90.Wgmma(n=32, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)
                acc = tf.zeros(Tensor[
                    (64, 32), "f32",
                    ((4 @ threads.warp, 2, 8 @ threads.lane8, 4, 4 @ threads.lane4, 2), (16, 8, 1, 512, 128, 64)),
                    "rmem",
                ])
                for k in tf.tile(K, BK):
                    with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                        with flat[0:1] as _lhs_loader:
                            lhs_ring = tf.empty(
                                Tensor[(64, BK), "bf16", Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))), "smem"],
                                buffers=3,
                            )
                            lhs = tf.schedule((a[:, k], lhs_ring), op=T.copy_async())
                    with Mesh(("thread",), layout=(128,), names=("thread",)) as flat:
                        with flat[0:1] as _rhs_loader:
                            rhs_ring = tf.empty(
                                Tensor[(BK, 32), "bf16", Layout(((2, 8), (4, 8)), ((64, 8), (128, 1))), "smem"],
                                buffers=3,
                            )
                            rhs = tf.schedule((b[k, :], rhs_ring), op=T.copy_async())
                    acc = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=wgmma))
                output = tf.zeros(Tensor[(64, 32), "bf16"])
                return tf.insert_slice(output, tf.cast(acc, dtype="bf16"), (0, 0))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class TensorMapWrittenAfterCopy:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
                with threads[0:32] as _first:
                    acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                    for i in range(4):
                        ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:1] as _writer:
                                row = tf.schedule((x[3 - i:4 - i, :], ring), op=T.copy_async())
                        fixed = tf.schedule((x[i:i + 1, :], row), op=T.copy_async_tensor())
                        held = tf.schedule((fixed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                        acc = tf.insert_slice(acc, held, (i, 0))
                    out = tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                return out
