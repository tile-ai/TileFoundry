# RUN: roundtrip %s:DotTiers
# RUN: execute %s:DotTiers %s:Reference --writes warp_c,cta_c --rtol 1e-4 --atol 1e-4

"""Both dot tiers in one host entry: a warp butterfly and a block contraction."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(topologies=(Topology("thread", 32),))
class DotWarp:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def dot_warp(
        warp_a: Tensor[(32, 32), "f32"],
        warp_b: Tensor[(32,), "f32"],
        warp_c: Tensor[(32,), "f32"],
    ):
        with Mesh((Topology("thread", 32),), Layout(shape=(32,), strides=(1,)), ("t",)) as mw:
            warp_a_view = T.tensor_view(
                T.ptr_of(warp_a),
                layout=(32 @ mw.t, 32),
            )
            warp_b_view = T.tensor_view(
                T.ptr_of(warp_b),
                layout=ShardLayout(Layout((32,), (1,)), (types.Broadcast(),), mw),
            )
            warp_c_view = T.tensor_view(
                T.ptr_of(warp_c),
                layout=(32 @ mw.t,),
            )
            T.dot(warp_a_view, warp_b_view, warp_c_view)


@module(topologies=(Topology("thread", 128),))
class DotCta:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def dot_cta(
        cta_a: Tensor[(128,), "f32"], cta_b: Tensor[(128,), "f32"], cta_c: Tensor[(1,), "f32"]
    ):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as mc:
            cta_a_view = T.tensor_view(
                T.ptr_of(cta_a), layout=(128 @ mc.t,)
            )
            cta_b_view = T.tensor_view(
                T.ptr_of(cta_b), layout=(128 @ mc.t,)
            )
            cta_c_view = T.tensor_view(
                T.ptr_of(cta_c), layout=ShardLayout(Layout((1,), (1,)), (types.Broadcast(),), mc)
            )
            cta_ws = T.alloc_tensor(Tensor[(4,), "f32", None, "smem"])
            T.dot(cta_a_view, cta_b_view, cta_c_view, cta_ws)


@module(entry="dot_tiers_host", target=cuda.Target("nvidia.h200_sxm"))
class DotTiers:
    warp = DotWarp
    cta = DotCta

    @prim_func(target=cpu.Target())
    def dot_tiers_host(
        warp_a: Tensor[(32, 32), "f32"],
        warp_b: Tensor[(32,), "f32"],
        warp_c: Tensor[(32,), "f32"],
        cta_a: Tensor[(128,), "f32"],
        cta_b: Tensor[(128,), "f32"],
        cta_c: Tensor[(1,), "f32"],
    ):
        launch(warp.dot_warp, warp_a, warp_b, warp_c, grid=(1, 1, 1), block=(32, 1, 1))
        launch(cta.dot_cta, cta_a, cta_b, cta_c, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(
        warp_a: Tensor[(32, 32), "f32"],
        warp_b: Tensor[(32,), "f32"],
        cta_a: Tensor[(128,), "f32"],
        cta_b: Tensor[(128,), "f32"],
    ):
        warp = tf.reduce(warp_a * warp_b, axes=(0, 1), keepdim=False, kind=ReduceKind.SUM)
        cta = tf.reduce(cta_a * cta_b, axes=(0,), keepdim=True, kind=ReduceKind.SUM)
        return tf.full_like(warp_b, value=0.0) + warp, cta
