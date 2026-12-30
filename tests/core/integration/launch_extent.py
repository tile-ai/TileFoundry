# RUN: not as_script %s:RawDim 2>&1 | filecheck %s --check-prefix=RAW
# RUN: not as_script %s:External 2>&1 | filecheck %s --check-prefix=EXTERNAL
# RUN: roundtrip %s:ForwardedDims
# RUN: roundtrip %s:AuthoredExtent
# RUN: not as_script %s:BoolAxis 2>&1 | filecheck %s --check-prefix=BOOL
# RUN: not as_script %s:NegativeAxis 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not as_script %s:OutOfRangeAxis 2>&1 | filecheck %s --check-prefix=AXIS
# RUN: not as_script %s:InlineTensorMap 2>&1 | filecheck %s --check-prefix=MAP
# RAW: launch extent references dimension variable 'S', which is not a bare axis of any forwarded tensor argument
# EXTERNAL: ParseError: Var has no attribute 'shape'
# BOOL: ShapeOf.axis must be a non-negative int, got True
# NEGATIVE: ShapeOf.axis must be a non-negative int, got -1
# AXIS: ShapeOf axis 9 is out of range for 'a'
# MAP: VerifyError: {{.*}}bind this value with a LetStmt and use its Var

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

S = DimVar("S", 1, 7)
N = DimVar("N", 1, 64)
K = DimVar("K", 1, 64)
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


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class ForwardedDims:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(N, 4), "f32"], b: Tensor[(4, K), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(b: Tensor[(4, K), "f32"], a: Tensor[(N, 4), "f32"]):
        launch(dev, a, b, grid=(N, ceildiv(N, K), 1), block=(3 * K, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class AuthoredExtent:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(N, 4), "f32"], b: Tensor[(4, K), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(N, 4), "f32"], b: Tensor[(4, K), "f32"]):
        launch(dev, a, b, grid=(shape_of(b, axis=1) + 1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class BoolAxis:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(N, 4), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(N, 4), "f32"]):
        launch(dev, a, grid=(shape_of(a, axis=True), 1, 1), block=(32, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class NegativeAxis:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(N, 4), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(N, 4), "f32"]):
        launch(dev, a, grid=(shape_of(a, axis=-1), 1, 1), block=(32, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class OutOfRangeAxis:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(N, 4), "f32"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(N, 4), "f32"]):
        launch(dev, a, grid=(shape_of(a, axis=9), 1, 1), block=(32, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class InlineTensorMap:
    @prim_func(target=CUDA)
    def dev(a: Tensor[(64, 32), "f32"], map_: Object["cuda.tensor_map"]):
        pass

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(64, 32), "f32"]):
        launch(
            dev, a, T.cuda.tensor_map(a, layout=((64, 32), (32, 1)), box=(8, 8)),
            grid=(1, 1, 1), block=(32, 1, 1),
        )
