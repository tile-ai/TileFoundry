from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    @func
    def helper(x: Tensor[(4,), "f32"], w: ConstTensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return x + w

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return helper(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: FunctionRef: hir Function call 'helper': arity mismatch — callee declares 2 parameter(s), call passed 1
# CHECK: at {{.*}}/parser_module_instance_missing_weight.py:[[# @LINE - 4]]:16
