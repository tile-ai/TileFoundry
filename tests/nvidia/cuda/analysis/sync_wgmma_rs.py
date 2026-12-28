# RUN: tilefoundry schedule finalize %s:WgmmaRs %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 128),), layout=(4, 8, 4), names=("warp", "lane8", "lane4")
# SYNC0:            ) as scope:
# SYNC0:                for _k in range(0, 2, 1):
# SYNC0:                    T.wgmma_commit_group()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_wait_group(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.wgmma_fence()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_commit_group()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.wgmma_wait_group(n=0)

"""An RS WGMMA issues four times and shares A with an ordinary register copy."""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 128)),
)
class WgmmaRs:
    @func
    def gemm(
        p: Tensor[(64, 64), "bf16"], v: Tensor[(64, 64), "bf16"]
    ) -> Tuple[Tensor[(64, 64), "f32", "umat"], Tensor[(64, 64), "bf16", "umat"]]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as m:
                pr = tf.schedule(
                    (p, tf.empty(Tensor[(64, 64), "bf16", ((4 @ m.warp, 2, 8 @ m.lane8, 4, 2, 4 @ m.lane4, 2), (16, 8, 1, 1024, 512, 128, 64)), "rmem"])), op=T.copy()
                )
                kept = tf.zeros(Tensor[(64, 64), "bf16", ((4 @ m.warp, 2, 8 @ m.lane8, 4, 2, 4 @ m.lane4, 2), (16, 8, 1, 1024, 512, 128, 64)), "rmem"])
                with m[0, 0, 0] as _writer:
                    vs = tf.schedule(
                        (v, tf.empty(Tensor[(64, 64), "bf16", (Layout(((4, 2, 8), (1, 64)), ((1024, 512, 64), (1024, 1))) | Swizzle(3, 3, 3)), "smem"])), op=T.copy()
                    )
                o = tf.zeros(Tensor[
                    (64, 64), "f32",
                    ((4 @ m.warp, 2, 8 @ m.lane8, 8, 4 @ m.lane4, 2,), (16, 8, 1, 512, 128, 64)),
                    "rmem",
                ])
                for _k in range(2):
                    o = tf.schedule(
                        (o, pr, vs),
                        op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(
                            n=64, dtype="bf16", form=T.cuda.sm90.Form.RS,
                            b_major=T.cuda.sm90.Major.MN,
                        )),
                    )
                    kept = tf.schedule((pr, kept), op=T.copy())
                output = tf.zeros(Tensor[(64, 64), "f32"])
                copied = tf.zeros(Tensor[(64, 64), "bf16"])
                return tf.insert_slice(output, o, (0, 0)), tf.insert_slice(copied, kept, (0, 0))
