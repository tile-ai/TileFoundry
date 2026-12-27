from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ModuleList(ScaledChild, 3)

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers[0.5](x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: ModuleList slot 'layers': index must be an integer scalar (role 'return_value') at {{.*}}/parser_module_instance_fractional_index.py:[[# @LINE - 3]]:16
