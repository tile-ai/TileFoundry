from tilefoundry.dsl import *
from tilefoundry.target import cpu

TARGET = cpu.Target()


@module(entry="run", target=TARGET)
class Root:
    @prim_func(target=TARGET)
    def run(x: Tensor[(8,), "f32"]):
        pass

# RUN: roundtrip %s:Root
# RUN: not tilefoundry scaffold %s:Root %t 2>&1 | filecheck %s
# CHECK: expected one device Target, found 0
