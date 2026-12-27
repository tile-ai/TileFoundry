from tilefoundry.dsl import *
from tilefoundry.target import cpu

TARGET = cpu.Target()


@module(entry="run", target=TARGET)
class Root:
    @prim_func(target=TARGET)
    def run(x: Tensor[(8,), "f32"]):
        pass

# RUN: roundtrip %s:Root | filecheck %s
# CHECK: @module(entry="run", target=cpu.Target())
# CHECK: class Root:
# CHECK: @prim_func(target=cpu.Target())
# CHECK: def run(x: Tensor[(8,), "f32"]):
# CHECK: pass
