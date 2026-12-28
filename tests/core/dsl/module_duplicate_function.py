# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ValueError: @module 'Dup': duplicate root binding 'dup'

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="dup", target=cpu.Target())
class Dup:
    @func
    def dup(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return x

    @func
    def dup(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return x + x
