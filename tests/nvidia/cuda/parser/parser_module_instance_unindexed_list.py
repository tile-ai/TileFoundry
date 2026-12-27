from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ModuleList(ScaledChild, 3)

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: symbol 'layers': ModuleList slot 'layers' must be indexed before calling (role 'return_value') at {{.*}}/parser_module_instance_unindexed_list.py:[[# @LINE - 3]]:16
