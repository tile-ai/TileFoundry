from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="device", target=cuda.Target("nvidia.h200_sxm"))
class ViewArgumentInline:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def device(x: Tensor[(32,), "f32"], out: Tensor[(32,), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            dst = T.tensor_view(T.ptr_of(out), layout=(32 @ thread.t,))
            T.copy(T.tensor_view(T.ptr_of(x), layout=(32 @ thread.t,)), dst)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError:
# CHECK-SAME: argument 0 of Copy is a Call(TensorView, ...); bind it with a LetStmt and pass its Var
