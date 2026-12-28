# RUN: not verify %s:Count 2>&1 | filecheck %s --check-prefix=COUNT
# RUN: not verify %s:Typed 2>&1 | filecheck %s --check-prefix=TYPE
# RUN: not verify %s:DeviceLaunch 2>&1 | filecheck %s --check-prefix=DEVICE
# RUN: not verify %s:SharedLaunch 2>&1 | filecheck %s --check-prefix=SHARED
# COUNT: arg count
# TYPE: arg[0] type
# DEVICE: a launch must be in a CPU function
# SHARED: must be in global or host memory

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="caller", target=_CUDA)
class Count:
    @prim_func(target=_CUDA)
    def callee(x: Tensor[(), "f32"]):
        pass

    @prim_func(target=_CUDA, output_count=0)
    def caller():
        callee()


@module(entry="caller", target=_CUDA)
class Typed:
    @prim_func(target=_CUDA)
    def callee(x: Tensor[(), "f32"]):
        pass

    @prim_func(target=_CUDA)
    def caller(y: Tensor[(), "i32"]):
        callee(y)


@module(entry="caller", target=_CUDA)
class DeviceLaunch:
    @prim_func(target=_CUDA)
    def callee(x: Tensor[(), "f32"]):
        pass

    @prim_func(target=_CUDA)
    def caller(x: Tensor[(), "f32"]):
        launch(callee, x, grid=(1, 1, 1), block=(1, 1, 1))


@module(entry="host", target=_CUDA)
class SharedLaunch:
    @prim_func(target=_CUDA)
    def device(x: Tensor[(2,), "f32", "smem"]):
        pass

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(2,), "f32", "smem"]):
        launch(device, x, grid=(1, 1, 1), block=(1, 1, 1))
