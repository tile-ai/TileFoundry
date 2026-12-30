# RUN: roundtrip %s:UnstatedWave
# RUN: not tilefoundry analyze %s --memory 2>&1 | filecheck %s --match-full-lines
# CHECK-NOT: Traceback
# CHECK: tilefoundry: error: memory: visitor context is missing cost contexts
# CHECK-NOT: StopIteration

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class UnstatedWave:
    @func
    def run(source: Tensor[(), "i64", "umat"]):
        return source + source
