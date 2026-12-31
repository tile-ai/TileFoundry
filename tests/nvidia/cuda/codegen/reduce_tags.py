# RUN: roundtrip %s:PartialTags
# RUN: emit %s:PartialTags | filecheck %s
# CHECK: tilefoundry::shard::P<tilefoundry::primitive::add_op>
# CHECK: tilefoundry::shard::P<tilefoundry::ops::mean_op>
# CHECK: tilefoundry::shard::P<tilefoundry::primitive::max_op>
# CHECK: tilefoundry::shard::P<tilefoundry::primitive::min_op>
# CHECK: tilefoundry::shard::P<tilefoundry::ops::absmax_op>
# RUN: not emit %s:UnknownReduction 2>&1 | filecheck %s --check-prefix=UNKNOWN
# UNKNOWN: Partial reduction 'median' names no ReduceKind

"""A CUDA shard layout carries the reduction tag of each Partial axis."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPS = (Topology("cta", 2), Topology("thread", 32))


@module(entry="host", target=_TARGET, topologies=_TOPS)
class PartialTags:
    units = Mesh(_TOPS, layout=((2,), (32,)))

    @prim_func(target=_TARGET, output_count=0)
    def kernel():
        with units:
            summed = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("sum"), B()), units), "smem"])
            averaged = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("mean"), B()), units), "smem"])
            highest = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("max"), B()), units), "smem"])
            lowest = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("min"), B()), units), "smem"])
            max_abs = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("abs_max"), B()), units), "smem"])

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(kernel, grid=(2, 1, 1), block=(32, 1, 1))


@module(entry="host", target=_TARGET, topologies=_TOPS)
class UnknownReduction:
    units = Mesh(_TOPS, layout=((2,), (32,)))

    @prim_func(target=_TARGET, output_count=0)
    def kernel():
        with units:
            unknown = T.alloc_tensor(tensor_type=Tensor[(32,), "f32", ShardLayout(Layout((32,)), (P("median"), B()), units), "smem"])

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(kernel, grid=(2, 1, 1), block=(32, 1, 1))
