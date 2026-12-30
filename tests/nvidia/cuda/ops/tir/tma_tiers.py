# RUN: roundtrip %s:TmaTiers
# RUN: execute %s:TmaTiers %s:Reference --writes bulk_b,odd_b
# RUN: execute %s:SecondWarpTiers %s:SecondWarpTiersReference --writes bulk_b,odd_b

"""Both staging tiers in one device function: a bulk run and a strided odd-sized run.

The block stages them in ``TmaTiers``, and only its second warp does in ``SecondWarpTiers``.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")


@module(
    entry="tma_tiers_host",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("thread", 128),),
)
class TmaTiers:
    """Both staging tiers in one device function, one operand pair each."""

    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def tma_tiers_device(
        bulk_a: Tensor[(256,), "f32"],
        bulk_b: Tensor[(256,), "f32"],
        odd_a: Tensor[(5,), "f32"],
        odd_b: Tensor[(5,), "f32"],
    ):
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
            bulk_view = T.tensor_view(
                T.ptr_of(bulk_a),
                layout=ShardLayout(
                    layout=Layout(shape=(256,), strides=(1,)), attrs=(types.Broadcast(),), mesh=m
                ),
            )
            bulk_stage = T.alloc_tensor(
                Tensor[
                    (256,),
                    "f32",
                    ShardLayout(
                        layout=Layout(shape=(256,), strides=(1,)),
                        attrs=(types.Broadcast(),),
                        mesh=m,
                    ),
                    "smem",
                ]
            )
            bulk_bar = T.alloc_tensor(Tensor[(1,), "i64", None, "smem"])
            T.mbarrier_init(bulk_bar, arrive_count=1)
            T.sync(m)
            T.copy_async_bulk(bulk_view, bulk_stage, bulk_bar)
            T.mbarrier_wait_parity(bulk_bar, 0)
            T.copy(bulk_stage, bulk_b)
        with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as mo:
            odd_view = T.tensor_view(
                T.ptr_of(odd_a),
                layout=ShardLayout(
                    layout=Layout(shape=(5,), strides=(1,)), attrs=(types.Broadcast(),), mesh=mo
                ),
            )
            odd_stage = T.alloc_tensor(
                Tensor[
                    (5,),
                    "f32",
                    ShardLayout(
                        layout=Layout(shape=(5,), strides=(1,)),
                        attrs=(types.Broadcast(),),
                        mesh=mo,
                    ),
                    "smem",
                ]
            )
            odd_bar = T.alloc_tensor(Tensor[(1,), "i64", None, "smem"])
            T.mbarrier_init(odd_bar, arrive_count=1)
            T.sync(mo)
            T.copy_async_bulk(odd_view, odd_stage, odd_bar)
            T.mbarrier_wait_parity(odd_bar, 0)
            T.copy(odd_stage, odd_b)

    @prim_func(target=cpu.Target())
    def tma_tiers_host(
        bulk_a: Tensor[(256,), "f32"],
        bulk_b: Tensor[(256,), "f32"],
        odd_a: Tensor[(5,), "f32"],
        odd_b: Tensor[(5,), "f32"],
    ):
        launch(
            tma_tiers_device,
            bulk_a,
            bulk_b,
            odd_a,
            odd_b,
            grid=(1, 1, 1),
            block=(128, 1, 1),
        )


@module(entry="second_warp_tiers_host", target=_CUDA, topologies=(Topology("thread", 64),))
class SecondWarpTiers:
    """The second warp of 64 threads stages 8 floats in bulk and 5 element by element.

    The first thread of that warp initialises both barriers, and the warp waits on them.
    """

    @prim_func(target=_CUDA)
    def second_warp_tiers_device(
        bulk_a: Tensor[(8,), "f32"],
        bulk_b: Tensor[(8,), "f32"],
        odd_a: Tensor[(5,), "f32"],
        odd_b: Tensor[(5,), "f32"],
    ):
        with Mesh((Topology("thread", 64),), Layout((2, 32), (32, 1))) as full:
            with full[1:2] as second:
                bulk_stage = T.alloc_tensor(Tensor[(8,), "f32", None, "smem"])
                odd_stage = T.alloc_tensor(Tensor[(5,), "f32", None, "smem"])
                bulk_bar = T.alloc_tensor(Tensor[(1,), "i64", None, "smem"])
                odd_bar = T.alloc_tensor(Tensor[(1,), "i64", None, "smem"])
                with full[1:2, :1] as _first:
                    T.mbarrier_init(bulk_bar, arrive_count=1)
                    T.mbarrier_init(odd_bar, arrive_count=1)
                    T.fence_proxy_async()
                T.sync(second)
                T.copy_async_bulk(bulk_a, bulk_stage, bulk_bar)
                T.copy_async_bulk(odd_a, odd_stage, odd_bar)
                T.mbarrier_wait_parity(bulk_bar, 0)
                T.mbarrier_wait_parity(odd_bar, 0)
                T.copy(bulk_stage, bulk_b)
                T.copy(odd_stage, odd_b)

    @prim_func(target=cpu.Target())
    def second_warp_tiers_host(
        bulk_a: Tensor[(8,), "f32"],
        bulk_b: Tensor[(8,), "f32"],
        odd_a: Tensor[(5,), "f32"],
        odd_b: Tensor[(5,), "f32"],
    ):
        launch(
            second_warp_tiers_device,
            bulk_a,
            bulk_b,
            odd_a,
            odd_b,
            grid=(1, 1, 1),
            block=(64, 1, 1),
        )


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(bulk_a: Tensor[(256,), "f32"], odd_a: Tensor[(5,), "f32"]):
        return bulk_a, odd_a


@module(entry="run", target=cpu.Target())
class SecondWarpTiersReference:
    @func
    def run(bulk_a: Tensor[(8,), "f32"], odd_a: Tensor[(5,), "f32"]):
        return bulk_a, odd_a
