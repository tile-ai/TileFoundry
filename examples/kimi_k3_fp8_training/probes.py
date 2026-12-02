"""Executable HIR probes for Part 2 modeling boundaries and Part 3 codegen gaps.

Covers:
1. Memory-pathway probes on SM100 (TMA SW128 + E8M0 two-stage ring staging,
   serialized ON_RETURN completion, TMEM scope declaration without tcgen05 ops,
   and ordinary F32->E8M0 cast vs. MX RCEIL discrepancy).
2. Distributed HSDP & MoonEP boundary probes (2x2 HSDP master/momentum/refresh,
   staged gradient reduction, same-kernel child call static-cost equivalence,
   and static Split uniform EP vs. MoonEP dynamic within-rank expert skew).
3. Live lowering and CUDA codegen requirement probes against current main.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

B200 = cuda.Target("nvidia.b200_sxm")
H200_4 = cuda.Target("nvidia.h200_sxm", device_count=4)


@module(
    entry="stage_fp8_and_scales",
    target=B200,
    topologies=(Topology("cta", 1), Topology("thread", 128)),
)
class TmaFp8ScaleStaging:
    """Two-stage TMA load/store ring for FP8 qdata (SW128) and E8M0 blocked scales."""

    @func
    def stage_fp8_and_scales(
        q_gmem: Tensor[(128, 128), "fp8e4m3"],
        s_gmem: Tensor[(32, 16), "f8e8m0"],
    ):
        with Mesh(("cta",), (1,), ("block",)):
            with Mesh(("thread",), (4, 32), ("warp", "lane")) as threads:
                with threads[0, :] as _producer_warp:
                    q_ring = tf.empty(
                        Tensor[
                            (128, 128),
                            "fp8e4m3",
                            Layout(((2, 8, 8), (1, 128)), ((8192, 1024, 128), (128, 1)))
                            | Swizzle(3, 4, 3),
                            "smem",
                        ],
                        buffers=2,
                    )
                    q_smem = tf.schedule((q_gmem, q_ring), op=T.copy_async_tensor())
                    s_ring = tf.empty(Tensor[(32, 16), "f8e8m0", "smem"], buffers=2)
                    s_smem = tf.schedule((s_gmem, s_ring), op=T.copy_async_tensor())
                    q_out_dst = tf.empty(Tensor[(128, 128), "fp8e4m3"])
                    q_out = tf.schedule((q_smem, q_out_dst), op=T.copy_async_tensor())
                    s_out_dst = tf.empty(Tensor[(32, 16), "f8e8m0"])
                    s_out = tf.schedule((s_smem, s_out_dst), op=T.copy_async_tensor())
                return q_out, s_out


@module(
    entry="tmem_stage",
    target=B200,
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class TmemStorageProbe:
    """Demonstrates SM100 tmem storage capacity modeling via unscheduled Reshard."""

    @func
    def tmem_stage(acc_in: Tensor[(128, 128), "f32"]):
        with Mesh(("cta",), (1,), ("block",)):
            acc_tmem = tf.reshard(acc_in, (128, 128), "tmem")
            return tf.reshard(acc_tmem, (128, 128), "gmem")


@module(
    entry="ordinary_cast",
    target=B200,
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class OrdinaryE8m0CastProbe:
    """Shows that generic F32 -> E8M0 Cast is nearest-exponent, not MX RCEIL."""

    @func
    def ordinary_cast(amax_vec: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (32,), ("lane",)):
            return tf.cast(amax_vec * 0.002232142857142857, "f8e8m0")


@module(
    entry="copy_e8m0",
    target=B200,
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class MinimalE8m0CodegenProbe:
    """Finalizes to TIR cleanly, isolating the missing f8e8m0 CUDA C++ dtype mapping."""

    @func
    def copy_e8m0(src: Tensor[(32,), "f8e8m0"]):
        with Mesh(("cta",), (1,), ("block",)):
            with Mesh(("thread",), (32,), ("lane",)) as threads:
                reg = tf.schedule(
                    (src, tf.empty(Tensor[(32,), "f8e8m0", (32 @ threads.lane,), "rmem"])),
                    op=T.copy(),
                )
                return tf.insert_slice(tf.empty(Tensor[(32,), "f8e8m0"]), reg, (0,))


@module(entry="forward", target=H200_4, topologies=(Topology("gpu", 4),))
class HsdpLayer:
    """Toy HSDP mixed-precision layer for autodiff and ownership boundary checks."""

    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))

    @func
    def forward(
        x: Tensor[(4 @ (mesh.replicate, mesh.shard), 8), "bf16", "gmem"],
        w: Tensor[(8 @ mesh.shard, 8), "f32", "gmem"],
    ):
        with mesh:
            full = tf.cast(tf.reshard(w, layout=(8, 8), storage="gmem"), "bf16")
            h = tf.cast(tf.matmul(x, full, b_layout="NK"), "f32")
            return tf.reduce(h * h, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False) * 0.25


HsdpForward, HsdpBackward = differentiate(HsdpLayer, wrt=("w",))
HSDP_X, HSDP_W = (param.type for param in HsdpLayer.entry_function().params)


@module(entry="step", target=H200_4, topologies=(Topology("gpu", 4),))
class HsdpFusedRefresh:
    """In-function FP32 master update + BF16 refresh on a 2x2 HSDP mesh."""

    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))
    forward_module = HsdpForward
    backward_module = HsdpBackward

    @func
    def step(x: HSDP_X, w: HSDP_W, momentum: HSDP_W):
        with mesh:
            original, saved = forward_module(x, w)
            loss = tf.reshard(original, layout=Layout((), ()), storage="gmem")
            gradient = backward_module(tf.full_like(loss, value=1.0), saved)
            next_momentum = momentum * 0.9 + gradient
            next_w = w - next_momentum * 0.01
            operand = tf.cast(next_w, "bf16")
            return loss, gradient, next_w, next_momentum, operand


@module(entry="refresh", target=H200_4, topologies=(Topology("gpu", 4),))
class ChildRefresh:
    """Child-module BF16 cast: same-kernel HIR call, not a separate runtime launch."""

    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))

    @func
    def refresh(w: HSDP_W):
        with mesh:
            return tf.cast(w, "bf16")


@module(entry="step", target=H200_4, topologies=(Topology("gpu", 4),))
class HsdpSeparateRefresh:
    """Child-module refresh variant demonstrating identical static HIR cost."""

    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))
    forward_module = HsdpForward
    backward_module = HsdpBackward
    refresh_module = ChildRefresh

    @func
    def step(x: HSDP_X, w: HSDP_W, momentum: HSDP_W):
        with mesh:
            original, saved = forward_module(x, w)
            loss = tf.reshard(original, layout=Layout((), ()), storage="gmem")
            gradient = backward_module(tf.full_like(loss, value=1.0), saved)
            next_momentum = momentum * 0.9 + gradient
            next_w = w - next_momentum * 0.01
            operand = refresh_module(next_w)
            return loss, gradient, next_w, next_momentum, operand


@module(entry="gradient", target=H200_4, topologies=(Topology("gpu", 4),))
class HsdpStagedGradient:
    """Explicit two-stage Partial,Partial -> Partial,Split -> Broadcast,Split reduction."""

    mesh = Mesh(("gpu",), (2, 2), names=("replicate", "shard"))

    @func
    def gradient(
        partial: Tensor[
            (8, 8),
            "f32",
            ((8, 8), (8, 1)) @ {mesh.replicate @ P("sum"), mesh.shard @ P("sum")},
            "gmem",
        ],
    ):
        with mesh:
            rs_layout = ShardLayout.from_logical(
                (8, 8),
                mesh,
                (Partial("sum"), Split(0)),
                storage="gmem",
                owners=H200_4.storage_owners,
            )
            reduced = tf.reshard(partial, layout=rs_layout, storage="gmem")
            sharded = ShardLayout.from_logical(
                (8, 8),
                mesh,
                (Broadcast(), Split(0)),
                storage="gmem",
                owners=H200_4.storage_owners,
            )
            return tf.reshard(reduced, layout=sharded, storage="gmem")


@module(entry="forward", target=B200, topologies=(Topology("cta", 1),))
class OutDtypeMatmulAutodiffProbe:
    """Triggers missing differentiate rule on MatMul(out_dtype='f32')."""

    @func
    def forward(x: Tensor[(16, 32), "bf16"], w: Tensor[(32, 16), "bf16"]):
        return tf.matmul(x, w, out_dtype="f32")


@module(entry="situ", target=B200, topologies=(Topology("cta", 1),))
class PureSituAutodiffProbe:
    """Isolates missing differentiate rule on Tanh in FP32 SiTU-GLU."""

    @func
    def situ(gate: Tensor[(16, 32), "bf16"], up: Tensor[(16, 32), "bf16"]):
        gf = tf.cast(gate, "f32")
        uf = tf.cast(up, "f32")
        return tf.cast((4.0 * tf.tanh(gf / 4.0) * tf.sigmoid(gf)) * (25.0 * tf.tanh(uf / 25.0)), "bf16")


@module(
    entry="stage_bf16",
    target=B200,
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class TmaBf16CodegenProbe:
    """Isolates host TensorMap CUDA codegen refusal on CopyAsyncTensor without f8e8m0."""

    @func
    def stage_bf16(x_gmem: Tensor[(64, 64), "bf16"]):
        with Mesh(("cta",), (1,), ("block",)):
            with Mesh(("thread",), (32,), ("lane",)):
                smem_buf = tf.empty(Tensor[(64, 64), "bf16", "smem"])
                x_smem = tf.schedule((x_gmem, smem_buf), op=T.copy_async_tensor())
                out_buf = tf.empty(Tensor[(64, 64), "bf16"])
                return tf.schedule((x_smem, out_buf), op=T.copy_async_tensor())


def build_subbyte_fp4_tma_probe():
    """Demonstrates Bits(dtype) % 8 == 0 refusal on 4-bit f4e2m1 TMA staging."""

    @module(entry="copy_f4", target=B200, topologies=(Topology("cta", 1), Topology("thread", 32)))
    class SubByteFp4TmaProbe:
        @func
        def copy_f4(src: Tensor[(128, 128), "f4e2m1"]):
            with Mesh(("cta",), (1,), ("block",)):
                with Mesh(("thread",), (32,), ("lane",)):
                    dst = tf.empty(Tensor[(128, 128), "f4e2m1", "smem"])
                    return tf.schedule((src, dst), op=T.copy_async_tensor())

    return SubByteFp4TmaProbe
