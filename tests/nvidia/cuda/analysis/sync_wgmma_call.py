# RUN: tilefoundry schedule finalize %s:WgmmaCall %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0-NOT:{{.*T\.(sync|cp_async_commit|cp_async_wait|wgmma_fence|wgmma_commit_group|wgmma_wait_group|fence_proxy_async)\(.*}}
# SYNC0:    def drain({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.fence_proxy_async()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_commit_group()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_wait_group(n=0)
# SYNC0:                drained(acc, value_3)

"""A retained callee reads a WGMMA accumulator before its group completes."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="drain")
class Drain:
    thread = Mesh((Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4"))

    @func
    def drain(
        acc: Tensor[
            (64, 16), "f32",
            ((4 @ thread.warp, 2, 8 @ thread.lane8, 2, 4 @ thread.lane4, 2), (16, 8, 1, 512, 128, 64)),
            "rmem",
        ]
    ) -> Tensor[(64, 16), "f32", "rmem"]:
        with Mesh(
            (Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4")
        ) as threads:
            held = tf.empty(Tensor[
                (64, 16), "f32",
                ((4 @ threads.warp, 2, 8 @ threads.lane8, 2, 4 @ threads.lane4, 2,),
                 (16, 8, 1, 512, 128, 64)), "rmem",
            ])
            return tf.schedule((acc, held), op=T.copy())


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 128)),
)
class WgmmaCall:
    drained = Drain

    @func
    def gemm(
        a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 16), "bf16"]
    ) -> Tensor[(64, 16), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as threads:
                output = tf.zeros(Tensor[(64, 16), "f32"])
                acc = tf.zeros(Tensor[
                    (64, 16), "f32",
                    ((4 @ threads.warp, 2, 8 @ threads.lane8, 2, 4 @ threads.lane4, 2,),
                     (16, 8, 1, 512, 128, 64)), "rmem",
                ])
                with threads[0, 0, 0] as _writer:
                    lhs = tf.schedule(
                        (a, tf.empty(Tensor[
                            (64, 16), "bf16", Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))), "smem",
                        ])),
                        op=T.copy(),
                    )
                    rhs = tf.schedule(
                        (tf.transpose(b, (1, 0)), tf.empty(Tensor[
                            (16, 16), "bf16", Layout(((2, 8), (2, 8)), ((64, 1), (128, 8))), "smem",
                        ])),
                        op=T.copy(),
                    )
                acc = tf.schedule(
                    (acc, lhs, rhs),
                    op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(
                        n=16, dtype="bf16", form=T.cuda.sm90.Form.SS,
                        a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K,
                    )),
                )
                return tf.insert_slice(output, drained(acc), (0, 0))


del Drain
