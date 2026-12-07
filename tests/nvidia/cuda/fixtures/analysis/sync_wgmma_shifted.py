"""WGMMAs inside ``flat[32:288]`` of 384 threads, which reaches no whole warpgroup but the second.

``IssueShiftedPlain`` issues a two-warpgroup WGMMA from a plain 256-thread mesh declared there.
The mesh is not a slice, so its region keeps no thread out: threads 32 to 287 issue, 96, 128
and 32 of three hardware warpgroups. Every share of the accumulator has a thread that reads
it, so only the rule that issuing threads be whole warpgroups refuses it.

``GroupInShiftedScope`` declares the 384 threads anew there and issues on its second
warpgroup, threads 128 to 255. The scope where the WGMMA and its reader meet names all 384
threads, but only 32 to 287 reach it.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Q_SMEM = ComposedLayout(Swizzle(3, 4, 3), 0, Layout(((8, 8), (3, 4, 16)), ((512, 64), (4096, 16, 1))))
K_SMEM = ComposedLayout(Swizzle(3, 4, 3), 0, Layout(((12, 8), (3, 4, 16)), ((512, 64), (6144, 16, 1))))
K_T16 = ComposedLayout(Swizzle(3, 4, 3), 0, Layout(((3, 4, 16), (2, 3, 2, 8)), ((6144, 16, 1), (3072, 1024, 512, 64))))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 384)))
class IssueShiftedPlain:
    @func
    def gemm(q: Tensor[(128, 192), "bf16"], k: Tensor[(96, 192), "bf16"]) -> Tensor[(128, 96), "f32"]:
        with Mesh(("thread",), layout=(384,), names=("t",)) as flat:
            out = tf.zeros(Tensor[(128, 96), "f32"])
            with flat[0:32] as _loader:
                q_s = tf.schedule((q[0:64, :], tf.empty(Tensor[(64, 192), "bf16", Q_SMEM, "smem"])), op=T.copy_async_tensor())
                k_s = tf.schedule((k, tf.empty(Tensor[(96, 192), "bf16", K_SMEM, "smem"])), op=T.copy_async_tensor())
            with flat[32:288] as _shifted:
                with Mesh(("thread",), layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as cg:
                    s = tf.schedule(
                        (tf.zeros(Tensor[(64, 96), "f32", ((4 @ cg.warp, 2, 8 @ cg.lane8, 2 @ cg.group, 3, 2, 4 @ cg.lane4, 2), (16, 8, 1, 3072, 1024, 512, 128, 64)), "rmem"]),
                         q_s, tf.bitcast(k_s, K_T16)),
                        op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K)),
                    )
                    stored = tf.schedule((s, tf.empty(Tensor[(64, 96), "f32", (64, 96)])), op=T.copy())
                    return tf.insert_slice(out, stored, (0, 0))


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 384)))
class GroupInShiftedScope:
    @func
    def gemm(a: Tensor[(64, 16), "bf16"], b: Tensor[(16, 16), "bf16"]) -> Tensor[(64, 16), "f32", "umat"]:
        with Mesh(("thread",), layout=(384,), names=("t",)) as flat:
            with flat[32:288] as _shifted:
                with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                    with threads[1, 0:1] as _loader:
                        lhs = tf.schedule(
                            (a, tf.empty(Tensor[(64, 16), "bf16", Layout(((8, 8), (2, 8)), ((128, 8), (64, 1))), "smem"])),
                            op=T.copy_async(),
                        )
                        rhs = tf.schedule(
                            (b, tf.empty(Tensor[(16, 16), "bf16", Layout(((2, 8), (2, 8)), ((64, 8), (128, 1))), "smem"])),
                            op=T.copy_async(),
                        )
                    with Mesh(threads[1:2, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as c:
                        acc = tf.zeros(Tensor[(64, 16), "f32", ((4 @ c.warp, 2, 8 @ c.lane8, 2, 4 @ c.lane4, 2), (16, 8, 1, 512, 128, 64)), "rmem"])
                        acc = tf.schedule(
                            (acc, lhs, rhs),
                            op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=16, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)),
                        )
                    output = tf.zeros(Tensor[(64, 16), "f32"])
                    with Mesh(threads[1:2, :], layout=(4, 8, 4), names=("warp", "lane8", "lane4")) as _c:
                        result = tf.insert_slice(output, acc, (0, 0))
                    return result
