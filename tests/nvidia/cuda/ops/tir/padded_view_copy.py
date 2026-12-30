# REQUIRES: sm89
# RUN: roundtrip %s:PaddedView
# RUN: execute %s:PaddedView %s:Reference --writes b
# RUN: execute %s:PaddedViewAda %s:Reference --writes b

"""Rows of four floats copied through a view two floats into a shared tile whose rows hold six."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.ir import types
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _rows(mesh, stride):
    return types.ShardLayout(types.Layout((128, 4), (stride, 1)), (types.Split(0),), mesh)


def _program(target):
    @module(entry="padded_view_host", target=target, topologies=(Topology("thread", 128),))
    class PaddedView:
        """The view starts 8 bytes into a 16-byte line, and each row 24 bytes after the last."""

        @prim_func(target=target)
        def padded_view_device(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
            with Mesh((Topology("thread", 128),), Layout(shape=(128,), strides=(1,)), ("t",)) as m:
                src = T.tensor_view(T.ptr_of(a), layout=_rows(m, 4))
                dst = T.tensor_view(T.ptr_of(b), layout=_rows(m, 4))
                tile = T.alloc_tensor(Tensor[(128, 6), "f32", "smem"])
                view = T.tensor_view(T.ptr_of(tile[0:128, 2:6]), layout=_rows(m, 6))
                T.copy(src, view)
                T.sync(m)
                T.copy(view, dst)

        @prim_func(target=cpu.Target())
        def padded_view_host(a: Tensor[(128, 4), "f32"], b: Tensor[(128, 4), "f32"]):
            launch(padded_view_device, a, b, grid=(1, 1, 1), block=(128, 1, 1))

    return PaddedView


PaddedView = _program(cuda.Target("nvidia.h200_sxm"))
PaddedViewAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(128, 4), "f32"]):
        return a
