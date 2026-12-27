from dataclasses import replace

from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = replace(ScaledChild, entry=None)

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return layers(x)

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: symbol 'layers': Module 'ScaledChild' declares no entry, so it has no default step. It declares run; name the function to use -- lookup('<name>') for the node, or <module>.<name>(...) to run it. The rule: tilefoundry spec core-ir default-step (role 'return_value') at {{.*}}/parser_module_instance_missing_entry.py:[[# @LINE - 3]]:16
