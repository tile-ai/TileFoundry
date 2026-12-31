# RUN: roundtrip %s:FusedScaledParent
# RUN: tilefoundry check %s:FusedTwin --device cpu --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=FUSED
# RUN: tilefoundry check %s:PairedTwin --device cpu --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=PAIRED
# RUN: tilefoundry check %s:StackedTwin --device cpu --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=STACKED
# RUN: tilefoundry check %s:NestedTwin --device cpu --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=NESTED
# RUN: tilefoundry check %s:LoopedTwin --device cpu --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=LOOPED
# RUN: not tilefoundry check %s:FusedScaledParent --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING
# FUSED: reference: evaluator on FusedScaledParent.fused
# FUSED: PASS
# PAIRED: PASS
# STACKED: PASS
# NESTED: PASS
# LOOPED: PASS
# MISSING: missing declared weight 'w'

from tests.nvidia.cuda.Inputs.evaluator.looped_child_call import _Looped as Looped
from tests.nvidia.cuda.parser.Inputs.scaled_modules import FusedScaledParent as FusedScaledParent
from tests.nvidia.cuda.parser.Inputs.scaled_modules import (
    NestedScaledMiddle,
    ScaledChild,
)
from tests.nvidia.cuda.parser.Inputs.scaled_modules import NestedScaledRoot as NestedScaledRoot
from tests.nvidia.cuda.parser.Inputs.scaled_modules import PairedScaledParent as PairedScaledParent
from tests.nvidia.cuda.parser.Inputs.scaled_modules import (
    StackedScaledParent as StackedScaledParent,
)
from tilefoundry import runtime
from tilefoundry.dsl import ModuleList


@runtime.module(ScaledChild)
class ScaledTwin:
    @runtime.func
    def run(self, x, w):
        return x * w


@runtime.module(FusedScaledParent)
class FusedTwin:
    scaled = ScaledTwin

    @runtime.func
    def fused(self, x):
        return self.scaled(x)


@runtime.module(PairedScaledParent)
class PairedTwin:
    left = ScaledTwin
    right = ScaledTwin

    @runtime.func
    def both(self, w):
        return self.left(w) + self.right(w)


@runtime.module(StackedScaledParent)
class StackedTwin:
    layers = ModuleList(ScaledTwin, 3)

    @runtime.func
    def run(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@runtime.module(NestedScaledMiddle)
class MiddleTwin:
    scaled = ScaledTwin

    @runtime.func
    def run(self, x):
        return self.scaled(x)


@runtime.module(NestedScaledRoot)
class NestedTwin:
    middle = MiddleTwin

    @runtime.func
    def run(self, x):
        return self.middle(x)


@runtime.module(Looped)
class LoopedTwin:
    scaled = ScaledTwin

    @runtime.func
    def looped(self, x):
        for _ in range(3):
            x = self.scaled(x)
        return x
