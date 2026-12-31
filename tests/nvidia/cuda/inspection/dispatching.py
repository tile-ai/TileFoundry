# RUN: roundtrip %s:_Dispatching | filecheck %s

# CHECK: ConstTensor[
# CHECK: @dispatch.specialize(pattern.Range("n_print", 1, 8))
# CHECK: leaf(x)

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_N = DimVar("n_print", 1, 8)

@module(entry="run")
class _WeightedAtAnySize:
    @func
    def run(x: Tensor[(_N, 8), "f32"], w: ConstTensor[(8, 8), "f32"]) -> Tensor[(_N, 8), "f32"]:
        return tf.matmul(x, w)


@module(entry="dispatch", target=cuda.Target("nvidia.h200_sxm"))
class _Dispatching:
    leaf = _WeightedAtAnySize

    @func
    def dispatch(x: Tensor[(_N, 8), "f32"]) -> Tensor[(_N, 8), "f32"]:
        pass

    @dispatch.specialize(pattern.Range("n_print", 1, 8))
    def child_dispatch(x: Tensor[(_N, 8), "f32"]) -> Tensor[(_N, 8), "f32"]:
        return leaf(x)
