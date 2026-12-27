from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ModuleList(ScaledChild, 3)

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers[-1](x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: symbol 'layers.-1': ModuleList slot 'layers': index -1 out of range for N=3 (role 'return_value') at {{.*}}/parser_module_instance_negative_index.py:[[# @LINE - 3]]:16
