# RUN: not tilefoundry check %s:MissingKernel --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING_KERNEL
# RUN: not tilefoundry check %s:ExtraKernel --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=EXTRA_KERNEL
# RUN: not tilefoundry check %s:ReservedInModule --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=RESERVED
# RUN: not tilefoundry check %s:ReservedInTwin --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=RESERVED
# RUN: not tilefoundry check %s:MissingChild --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING_CHILD

# MISSING_KERNEL: missing ['other']
# EXTRA_KERNEL: extra ['extra']
# RESERVED: a runtime twin reserves
# MISSING_CHILD: child module names
# MISSING_CHILD-SAME: missing ['child']

"""Runtime twins require a matching kernel and child for every semantic member."""

from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class TwoKernels:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x

    @func
    def other(x: Tensor[(4,), "f32"]):
        return x


@runtime.module(TwoKernels)
class MissingKernel:
    @runtime.func
    def run(self, x):
        return x


@runtime.module(TwoKernels)
class ExtraKernel:
    @runtime.func
    def run(self, x):
        return x

    @runtime.func
    def other(self, x):
        return x

    @runtime.func
    def extra(self, x):
        return x


@module(entry="run", target=cpu.Target())
class WithReservedMethod:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x

    def module(self):
        return self


@runtime.module(WithReservedMethod)
class ReservedInModule:
    @runtime.func
    def run(self, x):
        return x


@runtime.module(TwoKernels)
class ReservedInTwin:
    module = "reserved"

    @runtime.func
    def run(self, x):
        return x

    @runtime.func
    def other(self, x):
        return x


@module(entry="run", target=cpu.Target())
class Parent:
    child = TwoKernels

    @func
    def run(x: Tensor[(4,), "f32"]):
        return child(x)


@runtime.module(Parent)
class MissingChild:
    @runtime.func
    def run(self, x):
        return x
