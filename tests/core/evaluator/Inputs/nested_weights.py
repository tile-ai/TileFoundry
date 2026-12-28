"""Root and grandchild weights reached by an evaluator scope."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run")
class WeightLeaf:
    @func
    def run(x: Tensor[(1,), "f32"], w: ConstTensor[(1,), "f32"]):
        return x * w


@module(entry="run")
class WeightBranch:
    leaf = WeightLeaf

    @func
    def run(x: Tensor[(1,), "f32"]):
        return leaf(x)


@module(entry="run", target=cpu.Target())
class WeightRoot:
    branch = WeightBranch

    @func
    def run(x: Tensor[(1,), "f32"], w: ConstTensor[(1,), "f32"]):
        return branch(x * w)
