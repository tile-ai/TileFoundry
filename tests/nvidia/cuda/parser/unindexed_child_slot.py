# RUN: not as_script %s:UnindexedSlot 2>&1 | filecheck %s

# CHECK: ParseError: {{.*}}ModuleList slot 'layers' must be indexed before calling

"""Named TIR calls through indexed child slots, by constant and run-time index."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="run", topologies=(Topology("thread", 32),))
class Leaf:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="run", topologies=(Topology("thread", 32),))
class Other:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass



@module(entry="run", topologies=(Topology("thread", 32),))
class UnindexedStack:
    layers = ModuleList(Leaf, 3)
    mixed = ModuleList((Leaf, Other))

    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        layers(x)



@module(entry="main", target=CUDA, topologies=(Topology("thread", 32),))
class UnindexedSlot:
    a = UnindexedStack

    @prim_func(target=CUDA)
    def main(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        a.layers[2].run(x)
        a.layers[i].run(x)
        a.mixed[1].run(x)
