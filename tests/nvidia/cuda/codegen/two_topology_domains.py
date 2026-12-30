# RUN: roundtrip %s:_Parent
# RUN: execute %s:_Parent %s:Reference --writes o0,o1

"""A host that launches two child kernels, each on its own thread topology."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")


@module(topologies=(Topology("thread", 32),))
class _Left:
    @prim_func(target=_CUDA)
    def left_device(x: Tensor[(32,), "f32"], out: Tensor[(32,), "f32"]):
        with Mesh((Topology("thread", 32),), Layout((32,), (1,))) as thread:
            layout = ShardLayout(Layout((32,), (1,)), (Split(0),), thread)
            src = T.tensor_view(T.ptr_of(x), layout=layout)
            dst = T.tensor_view(T.ptr_of(out), layout=layout)
            T.copy(src, dst)
            T.sync(thread)


@module(topologies=(Topology("thread", 128),))
class _Right:
    @prim_func(target=_CUDA)
    def right_device(x: Tensor[(128,), "f32"], out: Tensor[(128,), "f32"]):
        with Mesh((Topology("thread", 128),), Layout((128,), (1,))) as thread:
            layout = ShardLayout(Layout((128,), (1,)), (Split(0),), thread)
            src = T.tensor_view(T.ptr_of(x), layout=layout)
            dst = T.tensor_view(T.ptr_of(out), layout=layout)
            T.copy(src, dst)
            T.sync(thread)


@module(entry="host", target=_CUDA)
class _Parent:
    left = _Left
    right = _Right

    @prim_func(target=cpu.Target())
    def host(
        x0: Tensor[(32,), "f32"],
        o0: Tensor[(32,), "f32"],
        x1: Tensor[(128,), "f32"],
        o1: Tensor[(128,), "f32"],
    ):
        launch(left.left_device, x0, o0, grid=(1, 1, 1), block=(32, 1, 1))
        launch(right.right_device, x1, o1, grid=(1, 1, 1), block=(128, 1, 1))


@module(entry="forward", target=cpu.Target())
class Reference:
    @func
    def forward(x0: Tensor[(32,), "f32"], x1: Tensor[(128,), "f32"]):
        return x0, x1
