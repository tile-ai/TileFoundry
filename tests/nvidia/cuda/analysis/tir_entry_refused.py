# RUN: roundtrip %s:Kernel
# RUN: not tilefoundry analyze %s:Kernel --memory 2>&1 | filecheck %s --match-full-lines
# CHECK-NOT: Traceback
# CHECK: tilefoundry: error: analyze requires an authored HIR entry, got PrimFunction
# CHECK-NOT: Traceback

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("thread", 1),))
class Kernel:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def run():
        pass
