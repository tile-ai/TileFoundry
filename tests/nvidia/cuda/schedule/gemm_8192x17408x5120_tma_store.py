# RUN: tilefoundry analyze %s %t.report --compute-cost --memory --roofline --performance 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# SCHEDULE_CANDIDATES-DAG: $.lines length = 1
# RUN: tilefoundry schedule candidates %s:GEMM_8192X17408X5120_TMA_STORE %t.schedule.candidates.json --json
# RUN: json_facts %t.schedule.candidates.json | filecheck %s --check-prefix=SCHEDULE_CANDIDATES --match-full-lines
# SCHEDULE_CANDIDATES-DAG: $.target = "nvidia.h200_sxm"

# RUN: filecheck %s --input-file %t.report --check-prefix=CLIREPORT --match-full-lines --strict-whitespace
# CLIQUIET-NOT: {{.+}}
# CLIREPORT-NOT:{{.+}}
# CLIREPORT:# analysis target=nvidia.h200_sxm module=GEMM_8192X17408X5120_TMA_STORE function=gemm topology=cta
# CLIREPORT-NEXT:# selection requested=compute-cost,memory,roofline,performance executed=compute-cost,memory,roofline,performance
# CLIREPORT-NEXT:# compute-cost {{.*}}
# CLIREPORT-NEXT:# memory traffic=gmem:r522.00MiB/w816.00MiB@logical,r16.20GiB/w816.00MiB@total,r16.20GiB/w816.00MiB@cta,r16.20GiB/w816.00MiB@thread;rmem:r43.30GiB/w42.77GiB@logical,r43.31GiB/w43.30GiB@total,r43.31GiB/w43.30GiB@cta,r183.88MiB/w173.19MiB@thread;smem:r16.20GiB/w522.00MiB@logical,r16.20GiB/w16.20GiB@total,r16.20GiB/w16.20GiB@cta,r3.00GiB/w15.94GiB@thread footprint=a:16.00KiB;b:32.00KiB;tile_dst:64.00KiB;out_3:64.00KiB footprint-precision=exact peak=gmem:522.00MiB;rmem:128.00KiB;smem:208.00KiB persistent=gmem:250.00MiB
# CLIREPORT-NEXT:#   buffer=b holds=175.56MiB time=m space=none reuse=10.46GiB fits=no precision=exact
# CLIREPORT-NEXT:#   buffer=a holds=3.88MiB time=n space=none reuse=83.75MiB fits=yes precision=exact
# CLIREPORT-NEXT:#   error="l2 reuse window m holds 175.56MiB at a 1-unit wave, exceeding capacity 47.68MiB"
# CLIREPORT-NEXT:# roofline {{.*}}
# CLIREPORT-NEXT:# performance {{.*}}
# CLIREPORT-EMPTY:
# CLIREPORT-NEXT:from __future__ import annotations
# CLIREPORT-EMPTY:
# CLIREPORT-NEXT:from tilefoundry.dsl import *
# CLIREPORT-EMPTY:
# CLIREPORT-NEXT:@func
# CLIREPORT-NEXT:def gemm(
# CLIREPORT-NEXT:    a: Tensor[(8192, 5120), "bf16"],
# CLIREPORT-NEXT:    b: Tensor[(5120, 17408), "bf16"]
# CLIREPORT-NEXT:) -> Tensor[(8192, 17408), "bf16"]:
# CLIREPORT-NEXT:    with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:  # memory peak=gmem:522.00MiB;smem:208.00KiB
# CLIREPORT-NEXT:        with Mesh((Topology("thread", 384),), layout=(3, 128), names=("warpgroup", "participant")) as thread:  # memory peak=gmem:522.00MiB;rmem:128.00KiB;smem:208.00KiB
# CLIREPORT-NEXT:            out = tf.zeros(type=Tensor[(8192, 17408), "bf16"])  # Tensor[(8192, 17408), "bf16"]; compute-cost {{[^;]+}}; memory traffic=gmem:r0/w272.00MiB@logical,r0/w272.00MiB@total,r0/w272.00MiB@cta,r0/w272.00MiB@thread footprint-precision=exact
# CLIREPORT-NEXT:            for m in tf.tile(8192, 128):
# CLIREPORT-NEXT:                for n in tf.tile(17408, 256):
# CLIREPORT-NEXT:                    with Mesh(thread[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as thread_2:  # memory peak=rmem:128.00KiB
# CLIREPORT-NEXT:                        acc = tf.zeros(type=Tensor[(128, 256), "f32", ((2 @ thread_2.group, 4 @ thread_2.warp, 2, 8 @ thread_2.lane8, 32, 4 @ thread_2.lane4, 2), (16384, 16, 8, 1, 512, 128, 64)), "rmem"])  # Tensor[(128, 256), "f32", ((2 @ thread_2.group, 4 @ thread_2.warp, 2, 8 @ thread_2.lane8, 32, 4 @ thread_2.lane4, 2), (16384, 16, 8, 1, 512, 128, 64)), "rmem"]; compute-cost {{[^;]+}}; memory traffic=rmem:r0/w128.00KiB@logical,r0/w128.00KiB@total,r0/w128.00KiB@cta,r0/w512B@thread footprint-precision=exact
# CLIREPORT-NEXT:                    for k in tf.tile(5120, 64):
# CLIREPORT-NEXT:                        with thread[:1, :32] as thread_3:  # memory peak=gmem:250.00MiB;smem:144.00KiB
# CLIREPORT-NEXT:                            v4 = a[m, k]  # Tensor[(128, 64), "bf16", ((128, 64), (5120, 1))]; compute-cost {{[^;]+}}; memory traffic=rmem:r16B/w0@logical,r16B/w0@total,r16B/w0@cta,r16B/w0@thread footprint-precision=exact
# CLIREPORT-NEXT:                            lhs_ring = tf.empty(type=Tensor[(128, 64), "bf16", Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3), "smem"], buffers=3)  # Tensor[(128, 64), "bf16", Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory footprint-precision=exact
# CLIREPORT-NEXT:                            lhs = tf.schedule((v4, lhs_ring), op=T.copy_async_tensor())  # Tensor[(128, 64), "bf16", Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory traffic=gmem:r16.00KiB/w0@logical,r16.00KiB/w0@total,r16.00KiB/w0@cta,r16.00KiB/w0@thread;smem:r0/w16.00KiB@logical,r0/w16.00KiB@total,r0/w16.00KiB@cta,r0/w16.00KiB@thread footprint=a:16.00KiB footprint-precision=exact; roofline {{.*}}; performance=[{{[0-9]+}}t+0,{{[0-9]+}}t+118)*80
# CLIREPORT-NEXT:                            v8 = b[k, n]  # Tensor[(64, 256), "bf16", ((64, 256), (17408, 1))]; compute-cost {{[^;]+}}; memory traffic=rmem:r16B/w0@logical,r16B/w0@total,r16B/w0@cta,r16B/w0@thread footprint-precision=exact
# CLIREPORT-NEXT:                            rhs_ring = tf.empty(type=Tensor[(64, 256), "bf16", Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3), "smem"], buffers=3)  # Tensor[(64, 256), "bf16", Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory footprint-precision=exact
# CLIREPORT-NEXT:                            rhs = tf.schedule((v8, rhs_ring), op=T.copy_async_tensor())  # Tensor[(64, 256), "bf16", Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory traffic=gmem:r32.00KiB/w0@logical,r32.00KiB/w0@total,r32.00KiB/w0@cta,r32.00KiB/w0@thread;smem:r0/w32.00KiB@logical,r0/w32.00KiB@total,r0/w32.00KiB@cta,r0/w32.00KiB@thread footprint=b:32.00KiB footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                        with Mesh(thread[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as thread_4:  # memory peak=rmem:128.00KiB;smem:144.00KiB
# CLIREPORT-NEXT:                            acc_3 = tf.schedule((acc, lhs, rhs), op=T.tiled_mma(atom=T.cuda.sm90.Wgmma(n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.MN)), repeat=(2, 1, 4))  # Tensor[(128, 256), "f32", ((2 @ thread_4.group, 4 @ thread_4.warp, 2, 8 @ thread_4.lane8, 32, 4 @ thread_4.lane4, 2), (16384, 16, 8, 1, 512, 128, 64)), "rmem"]; compute-cost {{[^;]+}}; memory traffic=rmem:r128.00KiB/w128.00KiB@logical,r128.00KiB/w128.00KiB@total,r128.00KiB/w128.00KiB@cta,r512B/w512B@thread;smem:r48.00KiB/w0@logical,r48.00KiB/w0@total,r48.00KiB/w0@cta,r8.25KiB/w0@thread footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                        acc = acc_3
# CLIREPORT-NEXT:                    with Mesh(thread[1:], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as thread_5:  # memory peak=rmem:128.00KiB;smem:64.00KiB
# CLIREPORT-NEXT:                        tile_out = tf.cast(acc, dtype="bf16")  # Tensor[(128, 256), "bf16", ShardLayout( layout=Layout((2, 4, 2, 8, 32, 4, 2), (16384, 16, 8, 1, 512, 128, 64)), attrs=(S(0), S(1), S(3), S(5)), mesh=thread_5, ), "rmem"]; compute-cost {{[^;]+}}; memory traffic=rmem:r128.00KiB/w64.00KiB@logical,r128.00KiB/w64.00KiB@total,r128.00KiB/w64.00KiB@cta,r512B/w256B@thread footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                        staged_dst = tf.empty(type=Tensor[(128, 256), "bf16", Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3), "smem"])  # Tensor[(128, 256), "bf16", Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory footprint-precision=exact
# CLIREPORT-NEXT:                        staged = tf.schedule((tile_out, staged_dst), op=T.copy())  # Tensor[(128, 256), "bf16", Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3), "smem"]; compute-cost {{[^;]+}}; memory traffic=rmem:r64.00KiB/w0@logical,r64.00KiB/w0@total,r64.00KiB/w0@cta,r256B/w0@thread;smem:r0/w64.00KiB@logical,r0/w64.00KiB@total,r0/w64.00KiB@cta,r0/w256B@thread footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                    with thread[:1, :32] as thread_6:  # memory peak=gmem:272.00MiB;smem:64.00KiB
# CLIREPORT-NEXT:                        tile_dst = tf.empty(type=Tensor[(128, 256), "bf16"])  # Tensor[(128, 256), "bf16"]; compute-cost {{[^;]+}}; memory footprint-precision=exact
# CLIREPORT-NEXT:                        tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())  # Tensor[(128, 256), "bf16"]; compute-cost {{[^;]+}}; memory traffic=gmem:r0/w64.00KiB@logical,r0/w64.00KiB@total,r0/w64.00KiB@cta,r0/w64.00KiB@thread;smem:r64.00KiB/w0@logical,r64.00KiB/w0@total,r64.00KiB/w0@cta,r64.00KiB/w0@thread footprint=tile_dst:64.00KiB footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                        out_3 = tf.insert_slice(out, tile, (m, n))  # Tensor[(8192, 17408), "bf16"]; compute-cost {{[^;]+}}; memory traffic=gmem:r64.00KiB/w64.00KiB@logical,r64.00KiB/w64.00KiB@total,r64.00KiB/w64.00KiB@cta,r64.00KiB/w64.00KiB@thread;rmem:r16B/w0@logical,r16B/w0@total,r16B/w0@cta,r16B/w0@thread footprint=tile_dst:64.00KiB;out_3:64.00KiB footprint-precision=exact; {{(roofline |performance=).*}}
# CLIREPORT-NEXT:                    out = out_3
# CLIREPORT-NEXT:                out = out
# CLIREPORT-NEXT:            return out
# CLIREPORT-NOT:{{.+}}

# RUN: tilefoundry schedule finalize %s:GEMM_8192X17408X5120_TMA_STORE %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: build %s:GEMM_8192X17408X5120_TMA_STORE

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=213088{{[,)]}}

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LOWER --match-full-lines
# LOWER: {{.*}}layout={{.*}} + ({{[0-9]+}} * {{[A-Za-z_][A-Za-z0-9_]*}}) | Swizzle(3, 3, 3),

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as [[MESH:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                T.fill({{.*}}
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                T.fence_proxy_async(storage="gmem")
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                T.sync([[MESH]])
# SYNC0:                for m in range(0, 8192, 128):
# SYNC0:                    for n in range(0, 17408, 256):
# SYNC0:                            T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        T.fence_proxy_async()
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        T.sync([[MESH]])
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                        with [[MESH]][:1, :32] as {{[a-zA-Z_][a-zA-Z0-9_]*}}:
# SYNC0-NOT:{{ *T\.(copy|fill|sync|fence_proxy_async|cuda\.copy_async_tensor_store).*}}
# SYNC0:                            T.cuda.copy_async_tensor_store({{.*}}

"""Store the winning three-stage schedule through shared memory with TMA.

A and B each occupy one SW128 TMA box. A ``T.copy`` stages the finished tile
in N-contiguous SW128 rows, then a reverse-direction TMA writes that box to
global memory. Its result already has the output window's storage and layout,
so the final ``tf.insert_slice`` identifies the destination without a copy.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 8192
K = 5120
N = 17408
BM = 128
BN = 256
BK = 64
STAGES = 3


@module(
    entry="gemm",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 384)),
)
class GEMM_8192X17408X5120_TMA_STORE:
    @func
    def gemm(
        a: Tensor[(M, K), "bf16"],
        b: Tensor[(K, N), "bf16"],
    ) -> Tensor[(M, N), "bf16"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(
                ("thread",), layout=(3, 128),
                names=("warpgroup", "participant"),
            ) as threads:
                wgmma = T.cuda.sm90.Wgmma(
                    n=256, dtype="bf16", form=T.cuda.sm90.Form.SS, a_major=T.cuda.sm90.Major.K)

                out = tf.zeros(Tensor[(M, N), "bf16"])
                for m in tf.tile(M, BM):
                    for n in tf.tile(N, BN):
                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            acc = tf.zeros(Tensor[(BM, BN), "f32", ((2 @ _compute.group, 4 @ _compute.warp, 2, 8 @ _compute.lane8, 32, 4 @ _compute.lane4, 2,), (16384, 16, 8, 1, 512, 128, 64)), "rmem"])

                        for k in tf.tile(K, BK):
                            with threads[0, :32] as _loader:
                                lhs_ring = tf.empty(
                                    Tensor[
                                        (128, 64), "bf16",
                                        Layout(((2, 8, 8), (4, 16)), ((4096, 512, 64), (16, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                lhs = tf.schedule(
                                    (a[m, k], lhs_ring),
                                    op=T.copy_async_tensor(),
                                )
                                rhs_ring = tf.empty(
                                    Tensor[
                                        (64, 256), "bf16",
                                        Layout(((4, 2, 8), (4, 64)), ((4096, 512, 64), (1024, 1))) | Swizzle(3, 3, 3),
                                        "smem",
                                    ],
                                    buffers=STAGES,
                                )
                                rhs = tf.schedule(
                                    (b[k, n], rhs_ring),
                                    op=T.copy_async_tensor(),
                                )

                            with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                                acc = tf.schedule(
                                    (acc, lhs, rhs),
                                    op=T.tiled_mma(atom=wgmma),
                                    repeat=(2, 1, 4),
                                )

                        with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as _compute:
                            tile_out = tf.cast(acc, dtype="bf16")
                            staged_dst = tf.empty(
                                Tensor[
                                    (128, 256), "bf16",
                                    Layout((128, (4, 64)), (64, (8192, 1))) | Swizzle(3, 3, 3),
                                    "smem",
                                ],
                            )
                            staged = tf.schedule((tile_out, staged_dst), op=T.copy())

                        with threads[0, :32] as _storer:
                            tile_dst = tf.empty(Tensor[(128, 256), "bf16", (128, 256)])
                            tile = tf.schedule((staged, tile_dst), op=T.copy_async_tensor())
                            out = tf.insert_slice(out, tile, (m, n))
                return out
