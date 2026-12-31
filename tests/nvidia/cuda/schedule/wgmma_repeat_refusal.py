# RUN: not tilefoundry analyze %s:Factor %t.json --memory --json 2>&1 | filecheck %s --check-prefix=FACTOR
# FACTOR: rhs iteration axis 1: repeat mode {{.*}} cannot factor as

"""WGMMA rejects invalid repeat modes, schedule scopes, and direct operand shapes."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Q_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), (3, 4, 16)), ((512, 64), (4096, 16, 1))))
K_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((12, 8), (3, 4, 16)), ((512, 64), (6144, 16, 1))))
K_T16 = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((3, 4, 16), (2, 3, 2, 8)), ((6144, 16, 1), (3072, 1024, 512, 64))))


def _wg(n):
    return T.cuda.sm90.Wgmma(n=n, dtype="bf16", form=T.cuda.sm90.Form.SS,
                             a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K)


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 384)))
class Factor:
    @func
    def gemm(q: Tensor[(64, 192), "bf16"], k: Tensor[(96, 192), "bf16"]) -> Tensor[(64, 96), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                with threads[0, :32] as _loader:
                    q_s = tf.schedule((q, tf.empty(Tensor[(64, 192), "bf16", Q_SMEM, "smem"])), op=T.copy_async_tensor())
                    k_s = tf.schedule((k, tf.empty(Tensor[(96, 192), "bf16", K_SMEM, "smem"])), op=T.copy_async_tensor())
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as cg:
                    s = tf.schedule(
                        (tf.zeros(Tensor[(64, 96), "f32", ((4 @ cg.warp, 2, 8 @ cg.lane8, 3, 2 @ cg.group, 4 @ cg.lane4, 4), (16, 8, 1, 3072, 1024, 128, 64)), "rmem"]),
                         q_s, tf.bitcast(k_s, K_T16)),
                        op=T.tiled_mma(atom=_wg(16)),
                    )
                    return tf.schedule((s, tf.empty(Tensor[(64, 96), "f32", (64, 96)])), op=T.copy())


# RUN: not as_script %s:ScheduledAcrossCtas 2>&1 | filecheck %s --check-prefix=SCOPE
# RUN: not as_script %s:DirectMultipleTiles 2>&1 | filecheck %s --check-prefix=TILE
# SCOPE: {{^}}IRError: ScheduleOp: T.cuda.sm90.Wgmma
# SCOPE: input 0 is laid out more finely than the scope it runs in
# TILE: {{^}}IRError: TiledMma: T.cuda.sm90.Wgmma
# TILE: acc: 128 does not match 64

TARGET = cuda.Target("nvidia.h200_sxm")
THREAD = Topology("thread", 128)
CTA = Topology("cta", 2)
LANES = Layout(((4, 8, 4),), ((32, 4, 1),))
LANE_NAMES = ("warp", "lane8", "lane4")
THREADS = Mesh((THREAD,), LANES, LANE_NAMES)
BLOCK_THREADS = Mesh(
    (CTA, THREAD), Layout(((2,), (4, 8, 4)), ((128,), (32, 4, 1))), ("c", *LANE_NAMES),
)
ACC_LAYOUT = Layout((2, 4, 2, 8, 2, 4, 2), (0, 16, 8, 1, 512, 128, 64))
ACC_BLOCK = ShardLayout(ACC_LAYOUT, (Split(0), Split(1), Split(3), Split(5)), BLOCK_THREADS)
ACC_THREAD = ShardLayout(ACC_LAYOUT, (Split(1), Split(3), Split(5)), THREADS)
LHS_LAYOUT = Layout(((2, 8, 8), (2, 8)), ((1024, 128, 8), (64, 1)))
RHS_LAYOUT = Layout(((2, 8), (2, 8)), ((64, 8), (128, 1)))


@module(entry="gemm", target=TARGET, topologies=(CTA, THREAD))
class ScheduledAcrossCtas:
    @func
    def gemm(
        acc: Tensor[(128, 16), "f32", ACC_BLOCK, "rmem"],
        lhs: Tensor[(128, 16), "bf16", LHS_LAYOUT, "smem"],
        rhs: Tensor[(16, 16), "bf16", RHS_LAYOUT, "smem"],
    ):
        with Mesh(("thread",), layout=LANES, names=LANE_NAMES) as _threads:
            return tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma))


@module(entry="gemm", target=TARGET, topologies=(THREAD,))
class DirectMultipleTiles:
    @prim_func(target=TARGET, output_count=0)
    def gemm(
        acc: Tensor[(128, 16), "f32", ACC_THREAD, "rmem"],
        lhs: Tensor[(128, 16), "bf16", LHS_LAYOUT, "smem"],
        rhs: Tensor[(16, 16), "bf16", RHS_LAYOUT, "smem"],
    ):
        with Mesh(("thread",), layout=LANES, names=LANE_NAMES) as _threads:
            T.tiled_mma(
                acc, lhs, rhs,
                atom=T.cuda.sm90.Wgmma(
                    n=16, dtype="bf16", form=T.cuda.sm90.Form.SS,
                    a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN,
                ),
            )
