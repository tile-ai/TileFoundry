# RUN: roundtrip %s:Overrun
# RUN: not tilefoundry check %s:Overrun --device cpu --inputs random --weights random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=OVERRUN
# RUN: not tilefoundry check %s:StackedScaledParent --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING
# OVERRUN: index 3 out of range for N=3
# MISSING: missing declared weight 'w'{{.*}}layers.0.w

from tests.nvidia.cuda.parser.Inputs.scaled_modules import ScaledChild
from tests.nvidia.cuda.parser.Inputs.scaled_modules import (
    StackedScaledParent as StackedScaledParent,
)
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class Overrun:
    layers = ModuleList(ScaledChild, 3)

    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        for i in range(4):
            x = layers[i](x)
        return x
