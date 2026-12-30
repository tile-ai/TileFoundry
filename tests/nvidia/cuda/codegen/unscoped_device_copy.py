"""CUDA cannot emit a whole-function device Copy without an execution mesh."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="copy", target=cuda.Target("nvidia.h200_sxm"))
class UnscopedDeviceCopy:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def copy(x: Tensor[(16,), "f32"], out: Tensor[(16,), "f32"]):
        T.copy(x, out)

# RUN: roundtrip %s:UnscopedDeviceCopy
# RUN: not emit %s 2>&1 | filecheck %s
# CHECK: CUDA device Copy requires an execution mesh
