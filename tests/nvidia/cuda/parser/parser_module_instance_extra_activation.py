from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ScaledChild

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers(x, x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: VerifyError: FunctionRef: hir Function call 'run': arity mismatch — callee declares 1 activation(s), call passed 2
# CHECK: at {{.*}}/parser_module_instance_extra_activation.py:[[# @LINE - 4]]:16
