# REQUIRES: sm89
# RUN: roundtrip %s:FillFromParameter
# RUN: execute %s:FillFromParameter %s:Reference --writes out
# RUN: execute %s:FillFromParameterAda %s:Reference --writes out

"""``T.fill`` with the value a rank-zero parameter holds in global memory."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


def _program(target):
    @module(
        entry="fill_scalar_host",
        target=target,
        topologies=(Topology("thread", 1),),
    )
    class FillFromParameter:
        @prim_func(target=target)
        def fill_scalar_device(value: Tensor[(), "f32"], out: Tensor[(1,), "f32"]):
            with Mesh((Topology("thread", 1),), layout=(1,), names=("t",)) as _thread:
                T.fill(out, value)

        @prim_func(target=cpu.Target())
        def fill_scalar_host(value: Tensor[(), "f32"], out: Tensor[(1,), "f32"]):
            launch(fill_scalar_device, value, out, grid=(1, 1, 1), block=(1, 1, 1))

    return FillFromParameter


FillFromParameter = _program(cuda.Target("nvidia.h200_sxm"))
FillFromParameterAda = _program(cuda.Target("nvidia.rtx_6000_ada"))


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(value: Tensor[(), "f32"]):
        return tf.reshape(value, new_shape=(1,))
