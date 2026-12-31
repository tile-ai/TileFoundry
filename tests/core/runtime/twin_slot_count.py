# RUN: roundtrip %s:Child
# RUN: not tilefoundry check %s:WrongName --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=NAME
# RUN: not tilefoundry check %s:WrongCount --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=COUNT
# RUN: not tilefoundry check %s:WrongIndexing --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=INDEX

# NAME: child module names
# NAME-SAME: missing ['layers']
# NAME-SAME: extra ['wrong']
# COUNT: slot 'layers': semantic N=3, indexed=True; runtime N=2
# INDEX: slot 'layers': semantic N=3, indexed=True; runtime N=1

"""A runtime twin must bind the same indexed children as its semantic Module."""

from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run")
class Child:
    @func
    def run(x: Tensor[(4,), "f32"]):
        return x


@module(entry="run", target=cpu.Target())
class Parent:
    layers = ModuleList(Child, 3)

    @func
    def run(x: Tensor[(4,), "f32"]):
        return layers[0](x)


@runtime.module(Child)
class ChildTwin:
    @runtime.func
    def run(self, x):
        return x


@runtime.module(Parent)
class WrongName:
    wrong = ModuleList(ChildTwin, 3)

    @runtime.func
    def run(self, x):
        return x


@runtime.module(Parent)
class WrongCount:
    layers = ModuleList(ChildTwin, 2)

    @runtime.func
    def run(self, x):
        return x


@runtime.module(Parent)
class WrongIndexing:
    layers = ChildTwin

    @runtime.func
    def run(self, x):
        return x
