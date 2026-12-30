# REQUIRES: sm89
# RUN: roundtrip %s:Sm89NestedSubsets
# RUN: execute %s:Sm89NestedSubsets
# RUN: tilefoundry schedule finalize %s:NestedSubsets %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*T\.(sync|cp_async_commit|cp_async_wait|wgmma_fence|wgmma_commit_group|wgmma_wait_group|fence_proxy_async)\(.*}}
# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("b",)) as cta:
# SYNC0:            with Mesh(("thread",), layout=(64,), names=("t",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with [[MESH0]][:32] as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                    for _row in range(0, 2, 1):
# SYNC0:                        T.sync([[MESH1]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with [[MESH0]][:1] as scope_2:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.sync([[MESH1]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with [[MESH0]][1:2] as scope_3:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                with [[MESH0]][32:] as scope_4:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    for _row_2 in range(0, 2, 1):
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy({{.*}}

"""A handoff in a loop on the first half of the threads, a read in a loop on the second half.

In the first half, one thread writes ``shared`` and another moves its head into
``tile`` each round. Both threads are in that half, so the barriers between them
run over it alone. Only the 64 thread mesh holds the mover and the readers, so
the barrier between the halves runs there.
"""
from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 64)))
class NestedSubsets:
    @func
    def gemm(x: Tensor[(8,), "f32"]) -> Tensor[(4,), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("b",)) as _cta:
            with Mesh(("thread",), layout=(64,), names=("t",)) as threads:
                with threads[:32] as _producer:
                    shared = tf.empty(Tensor[(8,), "f32", (8,), "smem"])
                    tile = tf.empty(Tensor[(4,), "f32", (4,), "smem"])
                    for _row in range(2):
                        with threads[0:1] as _writer:
                            shared = tf.schedule((x, shared), op=T.copy())
                        with threads[1:2] as _mover:
                            tile = tf.schedule((shared[:4], tile), op=T.copy())
                with threads[32:] as _consumer:
                    out = tf.empty(Tensor[(4,), "f32"])
                    for _row in range(2):
                        out = tf.schedule((tile, out), op=T.copy())
                    return out


Sm89NestedSubsets = _replace_target(NestedSubsets, target=cuda.Target("nvidia.rtx_6000_ada"))
