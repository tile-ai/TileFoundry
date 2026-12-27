from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:


    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return ScaledChild(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: op_call: instance calls must use a slot name in the @module class body (role 'return_value') at {{.*}}/parser_module_instance_unbound_slot.py:[[# @LINE - 3]]:16
