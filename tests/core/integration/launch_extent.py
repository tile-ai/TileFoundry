# RUN: not as_script %s:RawDim 2>&1 | filecheck %s --check-prefix=RAW
# RUN: not as_script %s:External 2>&1 | filecheck %s --check-prefix=EXTERNAL
# RAW: launch extent references dimension variable 'S', which is not a bare axis of any forwarded tensor argument
# EXTERNAL: ParseError: Var has no attribute 'shape'

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

S = DimVar("S", 1, 7)
CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class RawDim:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(8,), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(8,), "f32"]):
        launch(dev, a, grid=(S, 1, 1), block=(32, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class External:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(8,), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(8,), "f32"], y: Tensor[(S,), "f32"]):
        launch(dev, a, grid=(y.shape[0], 1, 1), block=(32, 1, 1))
