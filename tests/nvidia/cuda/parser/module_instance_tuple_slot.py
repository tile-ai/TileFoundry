from tests.nvidia.cuda.fixtures.shapes.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = (ScaledChild,)

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: @module 'Invalid': member 'layers' is a list/tuple of Modules; use ModuleList(definition, N) instead
