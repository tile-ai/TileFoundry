# RUN: roundtrip %s:Composed.root
# RUN: tilefoundry analyze %s:Composed.root --dim n_cli=4 | filecheck %s
# RUN: tilefoundry check %s:Composed.root --device cpu --inputs random --weights random --out output --fn nan_inf --dim n_cli=4 | filecheck %s --check-prefix=CHECK_RUN

# CHECK: def root(
# CHECK: leaf(x)
# CHECK: w: ConstTensor
# CHECK_RUN: PASS

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N = DimVar("n_cli", 1, 8)


@module(entry="run")
class Leaf:
    @func
    def run(x: Tensor[(N,), "f32"], w: ConstTensor[(1,), "f32"]) -> Tensor[(N,), "f32"]:
        return tf.mul(x, w)


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"))
class Composed:
    leaf = Leaf

    @func
    def root(x: Tensor[(N,), "f32"]) -> Tensor[(N,), "f32"]:
        return leaf(x)
