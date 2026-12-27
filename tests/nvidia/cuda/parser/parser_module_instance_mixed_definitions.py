from tests.nvidia.cuda.fixtures.shapes.scaled_modules import NestedScaledMiddle, ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ModuleList((ScaledChild, NestedScaledMiddle))

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers[i](x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: symbol 'layers.*': ModuleList slot 'layers': variable index requires the same definition (role 'return_value') at {{.*}}/parser_module_instance_mixed_definitions.py:[[# @LINE - 3]]:16
