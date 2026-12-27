# RUN: roundtrip %s | filecheck %s
# CHECK-NOT: from tilefoundry_nvidia.cuda.target import Target
# CHECK: from tests.nvidia.cuda.inspection.Inputs.providers import ProviderTarget
# CHECK-NOT: from tilefoundry_nvidia.cuda.target import Target

from tests.nvidia.cuda.inspection.Inputs.providers import ProviderTarget
from tilefoundry.dsl import *


@module(entry="run", target=ProviderTarget("nvidia.h200_sxm"))
class External:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x
