# RUN: tilefoundry schedule candidates %s %t.report 2>&1 | filecheck %s --check-prefix=CLIQUIET --allow-empty
# RUN: filecheck %s --input-file %t.report --check-prefix=CLIREPORT --match-full-lines --strict-whitespace -DSOURCE=%s
# CLIQUIET-NOT: {{.+}}
# CLIREPORT-NOT:{{.+}}
# CLIREPORT:source [[SOURCE]]
# CLIREPORT-NEXT:target nvidia.h200_sxm
# CLIREPORT-NEXT:  at:[[# @LINE + 154]]  tf.reshard  per cta  x=Tensor[(8192, 64), "bf16", ((8192, 64), (5120, 1))]  result=Tensor[(8192, 64), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 64), (0, 64, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), B()),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "smem"]
# CLIREPORT-NEXT:    refused     T.copy_async
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.copy_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy_reduce_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.ldmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((4, 8),), ((1, 4),))))
# CLIREPORT-NEXT:    refused     T.stmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 8, 4),), ((*gs, 4, 1),))))
# CLIREPORT-NEXT:  bt:[[# @LINE + 137]]  tf.reshard  per cta  x=Tensor[(64, 17408), "bf16"]  result=Tensor[(64, 17408), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 68, 256), (256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(B(), S(1)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "smem"]
# CLIREPORT-NEXT:    refused     T.copy_async
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.copy_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy_reduce_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.ldmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((4, 8),), ((1, 4),))))
# CLIREPORT-NEXT:    refused     T.stmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 8, 4),), ((*gs, 4, 1),))))
# CLIREPORT-NEXT:  part:[[# @LINE + 120]]  tf.matmul  per cta  lhs=Tensor[(8192, 64), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 64), (0, 64, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), B()),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "smem"]  rhs=Tensor[(64, 17408), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 68, 256), (256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(B(), S(1)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "smem"]  result=Tensor[(8192, 17408), "f32",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]
# CLIREPORT-NEXT:    refused     T.cuda.sm90.Wgmma  dtype=f16, form=SS, a_major=MN, b_major=MN
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 4, 8, 4),), ((*gs, 32, 4, 1),))))
# CLIREPORT-NEXT:    refused     T.cuda.sm80.Mma
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 4, 8),), ((*gs, 1, 4),))))
# CLIREPORT-NEXT:    refused     T.cuda.sm89.Mma
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 4, 8),), ((*gs, 1, 4),))))
# CLIREPORT-NEXT:  acc:[[# @LINE + 99]]  tf.add  per cta  lhs=Tensor[(8192, 17408), "f32",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]  rhs=Tensor[(8192, 17408), "f32",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]  result=Tensor[(8192, 17408), "f32",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]
# CLIREPORT-NEXT:    refused     T.binary
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:  <value>:[[# @LINE + 82]]  tf.cast  per cta  x=Tensor[(8192, 17408), "f32",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]  result=Tensor[(8192, 17408), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]
# CLIREPORT-NEXT:    refused     T.cast  cast_dtype=bf16
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:  <value>:[[# @LINE + 69]]  tf.reshard  per cta  x=Tensor[(8192, 17408), "bf16",
# CLIREPORT-NEXT:    ShardLayout(
# CLIREPORT-NEXT:        layout=Layout((64, 128, 68, 256), (0, 256, 0, 1)),
# CLIREPORT-NEXT:        attrs=(S(0), S(2)),
# CLIREPORT-NEXT:        mesh=Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")),
# CLIREPORT-NEXT:    ), "rmem"]  result=Tensor[(8192, 17408), "bf16"]
# CLIREPORT-NEXT:    refused     T.copy_async
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.copy_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy_reduce_async_tensor
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*one of {1}, 32),), ((*_, 1),))))
# CLIREPORT-NEXT:    refused     T.copy
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout((*execution_shape,), (*execution_strides,))))
# CLIREPORT-NEXT:    refused     T.ldmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((4, 8),), ((1, 4),))))
# CLIREPORT-NEXT:    refused     T.stmatrix
# CLIREPORT-NEXT:                  mesh: Mesh((Topology("cta", 4352),), layout=(64, 68), names=("bm", "bn")) does not match Mesh(('thread',), ComposedLayout(None, p0, Layout(((*g, 8, 4),), ((*gs, 4, 1),))))
# CLIREPORT-NOT:{{.+}}

# RUN: analyze %s:GEMM_8192X17408X5120_CTA_GRID --details schedule | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: roundtrip %s:GEMM_8192X17408X5120_CTA_GRID

# SCHEDULE: details.candidates_available = true
# SCHEDULE: details.sites.accepted_matmuls = 0
# SCHEDULE: details.sites.matmul_refusals length = 1
# SCHEDULE: details.sites.matmul_refusals[0] length = 3
# SCHEDULE: details.sites.matmul_refusals[0][0] = "T.cuda.sm80.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][1] = "T.cuda.sm89.Mma"
# SCHEDULE: details.sites.matmul_refusals[0][2] = "T.cuda.sm90.Wgmma"
# SCHEDULE: details.sites.matmuls = 1
# SCHEDULE: details.sites.reshards = 3
# SCHEDULE: details.sites.target = "nvidia.h200_sxm"

"""The real matmul as plain HIR: a CTA grid, and no instruction chosen yet.

M = 8192, K = 5120, N = 17408, split over a 64 x 68 grid of CTAs, one
128 x 256 tile of the output each (``M @ cta.bm``, ``N @ cta.bn``), with K
streamed through shared memory 64 at a time.  Nothing here is scheduled and
nothing names a thread: this is the program an author asks ``schedule
candidates`` about before writing the schedule, so what it states is each
CTA's tiles and the storage they move between.
"""
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 8192
K = 5120
N = 17408
BM = 128
BN = 256
BK = 64
GM = M // BM
GN = N // BN


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", GM * GN), Topology("thread", 384)))
class GEMM_8192X17408X5120_CTA_GRID:
    @func
    def gemm(a: Tensor[(M, K), "bf16"],
             b: Tensor[(K, N), "bf16"]) -> Tensor[(M, N), "bf16"]:
        with Mesh(("cta",), layout=(GM, GN), names=("bm", "bn")) as cta:
            acc = tf.zeros(Tensor[(M @ cta.bm, N @ cta.bn), "f32", "rmem"])
            for k in tf.tile(K, BK):
                at = tf.reshard(a[:, k], (M @ cta.bm, BK), "smem")
                bt = tf.reshard(b[k, :], (BK, N @ cta.bn), "smem")
                part = tf.matmul(at, bt, out_dtype="f32")
                acc = acc + tf.reshard(part, (M @ cta.bm, N @ cta.bn), "rmem")
            return tf.reshard(tf.cast(acc, "bf16"), (M, N), "gmem")
