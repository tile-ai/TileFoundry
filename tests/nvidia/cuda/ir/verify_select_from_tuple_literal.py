from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="device", target=cuda.Target("nvidia.h200_sxm"))
class SelectFromTupleLiteral:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def device(x: Tensor[(32,), "f32"], out: Tensor[(32,), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            dst = T.tensor_view(T.ptr_of(out), layout=(32 @ thread.t,))
            for i in range(1):
                chosen = (x, out)[i]
                src = T.tensor_view(T.ptr_of(chosen), layout=(32 @ thread.t,))
                T.copy(src, dst)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError:
# CHECK-SAME: TupleGetItem selects from a Tuple; bind the tuple with a LetStmt and select from its Var
