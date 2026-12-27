from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="device", target=cuda.Target("nvidia.h200_sxm"))
class TupleElementInline:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def device(x: Tensor[(32,), "f32"], out: Tensor[(32,), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("t",)) as thread:
            pair = (x, out)
            src = T.tensor_view(T.ptr_of(pair[0]), layout=(32 @ thread.t,))
            dst = T.tensor_view(T.ptr_of(out), layout=(32 @ thread.t,))
            T.copy(src, dst)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError:
# CHECK-SAME: Call(TupleGetItem, ...) may only appear as a direct LetStmt.value; found nested inside another Expr
