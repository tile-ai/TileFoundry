# RUN: roundtrip %s:Owner
# RUN: evaluate %s:Owner %s:Reference

"""Two slots referencing one leaf definition use their own weight paths."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="scale")
class Leaf:
    @func
    def scale(x: Tensor[(4,), "f32"], w: ConstTensor[(4,), "f32"]):
        return x * w


@module(entry="run", target=cpu.Target())
class Owner:
    left = Leaf
    right = Leaf

    @func
    def run(x: Tensor[(4,), "f32"]):
        return left(x), right(x)


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(4,), "f32"], w_left: Tensor[(4,), "f32"], w_right: Tensor[(4,), "f32"]):
        return x * w_left, x * w_right
