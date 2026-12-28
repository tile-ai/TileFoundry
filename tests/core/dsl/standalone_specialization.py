# RUN: roundtrip %s:Wrapped | filecheck %s
# CHECK: @module(entry="run")
# CHECK: def run(
# CHECK: pass
# CHECK: @run.specialize(pattern.Range("S", 1, 2))
# CHECK-NEXT: def narrow(

"""A specialization declared outside its eventual Module keeps its binding."""

from tilefoundry.dsl import *

S = DimVar("S", 1, 2)


@func
def run(x: Tensor[(S,), "f32"]) -> Tensor[(S,), "f32"]:
    pass


@run.specialize(pattern.Range("S", 1, 2))
def narrow(x: Tensor[(S,), "f32"]) -> Tensor[(S,), "f32"]:
    return x


@module(entry="run")
class Wrapped:
    run = run
