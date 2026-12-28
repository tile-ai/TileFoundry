# RUN: not as_script %s:StringModule 2>&1 | filecheck %s
# RUN: not as_script %s:StringFunction 2>&1 | filecheck %s

# CHECK: {{^}}TypeError: target must be a Target instance, not a string

"""Module and PrimFunction target declarations require a constructed Target."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target="cuda")
class StringModule:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return x + x


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 1),))
class StringFunction:
    @prim_func(target="cuda")
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), layout=(1,)) as threads:
            T.fill(x, 1.0)
