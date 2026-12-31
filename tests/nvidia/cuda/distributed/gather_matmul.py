# REQUIRES: sm89
# RUN: roundtrip %s:GatherMatMul
# RUN: tilefoundry schedule finalize %s:GatherMatMul %t.py
# RUN: execute %t.py:GatherMatMul %s:Reference --writes out --atol 1e-4

"""An all-gather that a MatMul reads while it computes.

Each card holds half of the columns of ``a``, which is the K axis. Step ``u`` stages the part
of card ``u`` in shared memory, so no card stores all of ``a`` in global memory. ``STEP`` is
the distance between the parts of two cards, in elements.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

M = 16
N = 8
K = 32
BK = 16
STEP = DimVar("S", 1, 2**40)


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(Topology("gpu", 2), Topology("cta", 1), Topology("thread", 32)),
)
class GatherMatMul:
    m = Mesh(("gpu",), (2,), names=("g",))

    @func
    def gemm(
        a: Tensor[(M, K), "bf16", ((M, 2 @ m.g, BK), (BK, STEP, 1))],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "f32"]:
        with Mesh(("gpu",), layout=(2,), names=("g",)) as _card:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as threads:
                    whole = tf.reshard(a, ((M, 2, BK), (BK, STEP, 1)), "gmem")
                    acc = tf.zeros(Tensor[(M, N), "f32", ((2, 8 @ threads.lane, 4 @ threads.warp, 2), (64, 8, 2, 1)), "rmem"])
                    for u in range(2):
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:16] as loader:
                                rows = ShardLayout(layout=Layout((M, BK), (BK, 1)), attrs=(S(0),), mesh=loader)
                                lhs_part = tf.reshard(whole[:, BK * u:BK * u + BK], rows)
                                lhs = tf.schedule((lhs_part, tf.empty(Tensor[(M, BK), "bf16", rows, "smem"])), op=T.copy_async())
                                rhs_rows = ShardLayout(layout=Layout((BK, N), (N, 1)), attrs=(S(0),), mesh=loader)
                                rhs_part = tf.reshard(b[BK * u:BK * u + BK, :], rhs_rows)
                                rhs = tf.schedule((rhs_part, tf.empty(Tensor[(BK, N), "bf16", rhs_rows, "smem"])), op=T.copy_async())
                        lhs = tf.reshard(lhs, (M, BK))
                        rhs = tf.reshard(rhs, (BK, N))
                        lhs_tile = tf.empty(Tensor[(M, BK), "bf16", ((2, 8 @ threads.lane, 2, 4 @ threads.warp, 2), (128, 16, 8, 2, 1)), "rmem"])
                        rhs_tile = tf.empty(Tensor[(BK, N), "bf16", ((2, 4 @ threads.warp, 2, 8 @ threads.lane), (64, 16, 8, 1)), "rmem"])
                        lhs_frag = tf.schedule((lhs, lhs_tile), op=T.ldmatrix())
                        rhs_frag = tf.schedule((rhs, rhs_tile), op=T.copy())
                        acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=T.cuda.sm80.Mma()))
                    return tf.insert_slice(tf.empty(Tensor[(M, N), "f32"]), acc, (0, 0))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(16, 32), "bf16"], b: Tensor[(32, 8), "bf16"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))
