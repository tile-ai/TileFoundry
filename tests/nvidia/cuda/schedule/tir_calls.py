# RUN: not as_script %s:Count 2>&1 | filecheck %s --check-prefix=COUNT
# RUN: not as_script %s:Typed 2>&1 | filecheck %s --check-prefix=TYPE
# RUN: not as_script %s:DeviceLaunch 2>&1 | filecheck %s --check-prefix=DEVICE
# RUN: not as_script %s:SharedLaunch 2>&1 | filecheck %s --check-prefix=SHARED
# RUN: not roundtrip %s:NonintegerSlot 2>&1 | filecheck %s --check-prefix=INDEX
# COUNT: arg count
# TYPE: arg[0] type
# DEVICE: a launch must be in a CPU function
# SHARED: must be in global or host memory
# INDEX: VerifyError: {{.*}}index must be an integer scalar

from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, types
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


def noninteger_slot():
    device = core.PrimFunction("device", (), core.Sequential(()), target=_CUDA)
    child = core.Module("Layer", (device,), entry="device", target=_CUDA)
    ref = core.FunctionRef(("layers", None), None)
    index = expr.Constant(0.5, type=types.TensorType.from_scalar(DType.f32))
    stmt = core.Evaluate(ref, (index,))
    caller = core.PrimFunction("caller", (), core.Sequential((stmt,)), target=_CUDA)
    return core.Module("NonintegerSlot", (caller,), entry="caller", children={"layers": (child,)}, target=_CUDA)


NonintegerSlot = noninteger_slot()
