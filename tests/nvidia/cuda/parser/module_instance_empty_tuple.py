from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="main", target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    layers = ModuleList(())

    @func
    def main(x: Tensor[(4,), "f32"], i: Tensor[(), "i32"]):
        return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: ModuleList requires a Module or a non-empty tuple of Modules
