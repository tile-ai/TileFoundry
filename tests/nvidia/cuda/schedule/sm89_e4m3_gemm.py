# REQUIRES: sm89
# RUN: evaluate %s:SignedGemm %s:SignedReference
# RUN: execute %s:Sm89SM89_E4M3_GEMM %s:ReferenceSM89_E4M3_GEMM
# RUN: not tilefoundry schedule candidates %s:SM89_E4M3_GEMM %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 512
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[3].memory.peaks[1].peak_bytes = 1024
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[4].memory.peaks[1].peak_bytes = 1280
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 512

# RUN: tilefoundry analyze %s:SM89_E4M3_GEMM %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:SM89_E4M3_GEMM %t.lowered.py
# RUN: verify %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH
# RUN: build %s:SM89_E4M3_GEMM --reload
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=GUARD --match-full-lines --strict-whitespace

# GUARD:    def gemm(
# GUARD:            ) as [[SCOPE:[a-zA-Z_0-9]+]]:
# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:                for {{.*}} in range({{.*}}):
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.sync([[SCOPE]])
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                            T.copy_async({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.cp_async_commit({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.cp_async_wait({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.sync([[SCOPE]])
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.copy({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.sync([[SCOPE]])
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                            T.copy_async({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.cp_async_commit({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.cp_async_wait({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.sync([[SCOPE]])
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.copy({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                    T.tiled_mma({{.*}})
# GUARD-NOT:{{.*}}T.{{(sync|copy_async|cp_async_commit|cp_async_wait|copy|tiled_mma)}}({{.*}}
# GUARD:                T.copy({{.*}})
# GUARD-NOT:{{.*}}for {{.*}}
# GUARD:    @prim_func(target=cpu.Target())

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=SYNC0 --strict-whitespace --match-full-lines

# SYNC0-NOT:{{.*T\.(sync|cp_async_commit|cp_async_wait|wgmma_fence|wgmma_commit_group|wgmma_wait_group|fence_proxy_async)\(.*}}
# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for k in range(0, 128, 32):
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with [[MESH1]][:16] as scope_2:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with [[MESH2]][:8] as scope_4:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.copy({{.*}}

"""Stage E4M3 K slices through shared memory with cp.async for the SM89 warp MMA.

One warp computes the 16 x 8 F32 tile of A (16, 128) by B, the (K, N) view of a
row-major (N, K) weight. Each 32-wide K slice is copied by threads that own
disjoint parts of it: 16 threads one row of A each, 8 threads one K-contiguous
column of B each. The whole slices are then read through views of the same shared
memory, ``T.copy`` gathers them into the SM89 atom's fragments, and the MMA
accumulates. The waits and barriers between the copies and their consumers belong
to the implementation, as in ``tests/nvidia/cuda/inspection/e4m3_gemm.py``.
"""

from dataclasses import replace as _replace_target

from tests.nvidia.cuda.schedule.Inputs.e4m3_reference import (
    ReferenceSM89_E4M3_GEMM as ReferenceSM89_E4M3_GEMM,
)
from tests.nvidia.cuda.schedule.Inputs.e4m3_reference import SignedInputs
from tests.nvidia.cuda.schedule.Inputs.e4m3_reference import SignedReference as SignedReference
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 16
N = 8
K = 128
BK = 32


@module(
    entry="gemm",
    target=cuda.Target("nvidia.rtx_6000_ada"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class SM89_E4M3_GEMM:
    @func
    def gemm(
        a: Tensor[(M, K), "fp8e4m3"],
        b: Tensor[(K, N), "fp8e4m3", ((K, N), (1, K))],
    ) -> Tensor[(M, N), "f32", "umat"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as threads:
                atom = T.cuda.sm89.Mma()
                acc = tf.zeros(Tensor[
                    (M, N), "f32",
                    ((2, 8 @ threads.lane, 4 @ threads.warp, 2), (64, 8, 2, 1)), "rmem",
                ])
                for k in tf.tile(K, BK):
                    with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                        with flat[0:M] as rows:
                            lhs_runs = tf.reshard(
                                a[:, k],
                                ShardLayout(layout=Layout((M, BK), (K, 1)), attrs=(S(0),), mesh=rows),
                            )
                            lhs_stage = tf.empty(
                                Tensor[
                                    (M, BK), "fp8e4m3",
                                    ShardLayout(layout=Layout((M, BK), (BK, 1)), attrs=(S(0),), mesh=rows),
                                    "smem",
                                ]
                            )
                            lhs = tf.schedule((lhs_runs, lhs_stage), op=T.copy_async())
                    lhs = tf.reshard(lhs, (M, BK))
                    lhs_frag_dst = tf.empty(
                        Tensor[
                            (M, BK), "fp8e4m3",
                            ((2, 8 @ threads.lane, 2, 4 @ threads.warp, 4), (256, 32, 16, 4, 1)),
                            "rmem",
                        ]
                    )
                    lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.copy())
                    with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                        with flat[0:N] as columns:
                            rhs_runs = tf.reshard(
                                b[k, :],
                                ShardLayout(layout=Layout((BK, N), (1, K)), attrs=(S(1),), mesh=columns),
                            )
                            rhs_stage = tf.empty(
                                Tensor[
                                    (BK, N), "fp8e4m3",
                                    ShardLayout(layout=Layout((BK, N), (1, BK)), attrs=(S(1),), mesh=columns),
                                    "smem",
                                ]
                            )
                            rhs = tf.schedule((rhs_runs, rhs_stage), op=T.copy_async())
                    rhs = tf.reshard(rhs, ((BK, N), (1, BK)))
                    rhs_frag_dst = tf.empty(
                        Tensor[
                            (BK, N), "fp8e4m3",
                            ((2, 4 @ threads.warp, 4, 8 @ threads.lane), (128, 32, 8, 1)),
                            "rmem",
                        ]
                    )
                    rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                    acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=atom))
                output = tf.zeros(Tensor[(M, N), "f32"])
                return tf.insert_slice(output, acc, (0, 0))


Sm89SM89_E4M3_GEMM = _replace_target(SM89_E4M3_GEMM, target=cuda.Target("nvidia.rtx_6000_ada"))

# LAUNCH: launch(gemm,
# LAUNCH: dynamic_smem=512{{[,)]}}


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class SignedGemm:
    inputs = SignedInputs
    gemm = SM89_E4M3_GEMM

    @func
    def run(a: Tensor[(16, 128), "fp8e4m3"], b: Tensor[(128, 8), "fp8e4m3", ((128, 8), (1, 128))]):
        lhs, rhs = inputs(a, b)
        return gemm(lhs, rhs)
