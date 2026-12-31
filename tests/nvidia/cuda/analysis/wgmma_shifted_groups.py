# RUN: roundtrip %s:ShiftedGroups
# RUN: tilefoundry schedule finalize %s:ShiftedGroups %t.finalized1.py
# RUN: filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines --input-file %t.finalized1.py

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh(("cta",), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(("thread",), layout=(384,), names=("t",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with Mesh(
# SYNC0:                    [[MESH0]][128:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")
# SYNC0:                ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                    rhs_pointer = T.ptr_of({{.*}})
# SYNC0-NEXT:                    [[ACC:[a-zA-Z_][a-zA-Z0-9_]*]] = T.tensor_view({{.*}}
# SYNC0-NEXT:                        acc_pointer,
# SYNC0-NEXT:                        layout=ShardLayout(
# SYNC0-NEXT:                        layout=Layout((4, 2, 8, 8, 4, 2), (16, 8, 1, 512, 128, 64)),
# SYNC0-NEXT:                        attrs=(V(), S(0), S(2), S(4)),
# SYNC0-NEXT:                        mesh=[[MESH1]],
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NEXT:                        [[ACC]],

"""``schedule/hir/wgmma_b_mn_major_grouped_n64.py`` with its two warpgroups at threads 128 to 383.

The consumers are ``flat[128:384]`` of a 384-thread CTA, and thread 0 writes A and B.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

A = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), 16), ((512, 64), 1)))
B = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((2, 8), (2, 1, 64)), ((512, 64), (4096, 1024, 1))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 384)))
class ShiftedGroups:
    @func
    def gemm(a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 128), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(384,), names=("t",)) as flat:
                with flat[0:1] as _writer:
                    lhs = tf.schedule((a, tf.empty(Tensor[(64, 16), "bf16", A, "smem"])), op=T.copy())
                    rhs = tf.schedule((b, tf.empty(Tensor[(16, 128), "bf16", B, "smem"])), op=T.copy())
                with Mesh(flat[128:384], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as threads:
                    acc = tf.zeros(Tensor[(64, 128), "f32", ((4 @ threads.warp, 2, 8 @ threads.lane8, 2 @ threads.group, 8, 4 @ threads.lane4, 2), (16, 8, 1, 4096, 512, 128, 64)), "rmem"])
                    result = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=64, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN)))
                    out = tf.zeros(Tensor[(64, 128), "f32"])
                    return tf.insert_slice(out, result, (0, 0))
