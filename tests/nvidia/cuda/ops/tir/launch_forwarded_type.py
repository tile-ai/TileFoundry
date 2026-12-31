# RUN: not as_script %s:ForwardedTypeMismatch 2>&1 | filecheck %s
# CHECK: {{^}}VerifyError: {{.*}}forwarded arg[0] type

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="host", target=CUDA)
class ForwardedTypeMismatch:
    @prim_func(target=CUDA)
    def device(value: Tensor[(8,), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(value: Tensor[(8,), "f32", Layout((8,), (2,))]):
        launch(device, value, grid=(1, 1, 1), block=(1, 1, 1))
