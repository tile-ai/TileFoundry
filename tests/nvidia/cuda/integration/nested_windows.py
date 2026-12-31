# REQUIRES: sm89
# RUN: roundtrip %s:RowThroughTwoWindows
# RUN: execute %s:RowThroughTwoWindows %s:Reference --writes c

"""A CUDA register view formed from two nested slices."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.rtx_6000_ada"))
class RowThroughTwoWindows:
    @prim_func(target=cuda.Target("nvidia.rtx_6000_ada"))
    def device(c: Tensor[(8, 32), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _warp:
            held = T.alloc_tensor(
                tensor_type=Tensor[(8, 32), "f32", ((8, 32 @ _warp.lane), (32, 1)), "rmem"]
            )
            T.fill(held, 1.0)
            row = T.tensor_view(
                T.ptr_of(held[2:6, :][1:2, :]), layout=((1, 32 @ _warp.lane), (32, 1))
            )
            T.fill(row, 0.0)
            c_view = T.tensor_view(T.ptr_of(c), layout=(8, 32 @ _warp.lane))
            T.copy(held, c_view)

    @prim_func(target=cpu.Target())
    def host(c: Tensor[(8, 32), "f32"]):
        launch(device, c, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class Reference:
    @func
    def run():
        ones = tf.zeros(Tensor[(8, 32), "f32"]) + 1.0
        zeros = tf.zeros(Tensor[(1, 32), "f32"])
        return tf.insert_slice(ones, zeros, (3, 0))
