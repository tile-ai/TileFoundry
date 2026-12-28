# RUN: as_script %s:Model %s:Model | filecheck %s
# CHECK: ReloadTarget()
# CHECK: class Model
# CHECK: class Model

from _provider import ReloadTarget

from tilefoundry.dsl import *


@module(entry="main", target=ReloadTarget())
class Model:
    @func
    def main(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return x
