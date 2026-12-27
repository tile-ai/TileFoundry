# RUN: execute %s:_TwoCopyLaunches %s:Reference --writes out0,out1 --copies 2
# RUN: roundtrip %s:_TwoCopyLaunches --prepare lower

"""A host entry that launches two copy kernels, one after the other."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
class _TwoCopyLaunches:
    """Two concrete kernels used by the end-to-end multi-launch check."""

    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def first(x: Tensor[(1, 128), "f32"], out: Tensor[(1, 128), "f32"]):
        with Mesh((Topology("thread", 1),), Layout((1,), (1,))) as thread:
            view = T.tensor_view(
                T.ptr_of(x),
                layout=ShardLayout(
                    layout=Layout((1, 128), (128, 1)),
                    attrs=(B(),),
                    mesh=thread,
                ),
            )
            out_view = T.tensor_view(
                T.ptr_of(out),
                layout=ShardLayout(
                    layout=Layout((1, 128), (128, 1)),
                    attrs=(B(),),
                    mesh=thread,
                ),
            )
            T.copy(view, out_view)
            T.sync(thread)

    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def second(x: Tensor[(1, 128), "f32"], out: Tensor[(1, 128), "f32"]):
        with Mesh((Topology("thread", 1),), Layout((1,), (1,))) as thread:
            view = T.tensor_view(
                T.ptr_of(x),
                layout=ShardLayout(
                    layout=Layout((1, 128), (128, 1)),
                    attrs=(B(),),
                    mesh=thread,
                ),
            )
            out_view = T.tensor_view(
                T.ptr_of(out),
                layout=ShardLayout(
                    layout=Layout((1, 128), (128, 1)),
                    attrs=(B(),),
                    mesh=thread,
                ),
            )
            T.copy(view, out_view)
            T.sync(thread)

    @prim_func(target=cpu.Target())
    def host(
        x0: Tensor[(1, 128), "f32"],
        out0: Tensor[(1, 128), "f32"],
        x1: Tensor[(1, 128), "f32"],
        out1: Tensor[(1, 128), "f32"],
    ):
        launch(first, x0, out0, grid=(1, 1, 1), block=(1, 1, 1))
        launch(second, x1, out1, grid=(1, 1, 1), block=(1, 1, 1))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x0: Tensor[(1, 128), "f32"], x1: Tensor[(1, 128), "f32"]):
        return x0, x1
