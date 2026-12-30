# RUN: roundtrip %s:Engines
# RUN: emit %s:Engines | filecheck %s
# RUN: emit %s:SymbolicRows | filecheck %s --check-prefix=SYMBOLIC
# RUN: not emit %s:OtherBlocks 2>&1 | filecheck %s --check-prefix=UNDIVIDABLE
# UNDIVIDABLE: do not have a decidable divisibility relation
# SYMBOLIC: __shared__ __align__(128) float buf_{{[0-9]+}}_buf[256];
# CHECK: __shared__ __align__(128) float thread_split_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float cta_thread_split_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float cta_split_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float shared_mode_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float cta_only_{{[0-9]+}}_buf[16];
# CHECK: __shared__ __align__(128) float thread_only_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(256) float swizzled_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float sliced_{{[0-9]+}}_buf[1024];
# CHECK: __shared__ __align__(128) float sliced_ctas_{{[0-9]+}}_buf[1024];
# CHECK: __shared__ __align__(128) float nested_{{[0-9]+}}_buf[1024];
# CHECK: __shared__ __align__(128) float partial_{{[0-9]+}}_buf[512];
# CHECK: float registers_{{[0-9]+}}_buf[16];

"""Shared storage keeps each CTA's complete slice, while registers split across threads."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_CTA = Topology("cta", 4)
_THREAD = Topology("thread", 32)


@module(entry="host", target=_CUDA, topologies=(_CTA, _THREAD))
class Engines:
    units = Mesh((_CTA, _THREAD), layout=((4,), (32,)))
    blocks = Mesh((_CTA,), layout=(4,))
    lanes = Mesh((_THREAD,), layout=(32,))

    @prim_func(target=_CUDA, output_count=0)
    def kernel():
        with units:
            thread_split = T.alloc_tensor(
                tensor_type=Tensor[(32, 16), "f32", ShardLayout(Layout((32, 16)), (B(), S(0)), units), "smem"]
            )
            cta_thread_split = T.alloc_tensor(
                tensor_type=Tensor[(4, 32, 16), "f32", ShardLayout(Layout((4, 32, 16)), (S(0), S(1)), units), "smem"]
            )
            cta_split = T.alloc_tensor(
                tensor_type=Tensor[(4, 32, 16), "f32", ShardLayout(Layout((4, 32, 16)), (S(0), B()), units), "smem"]
            )
            shared_mode = T.alloc_tensor(
                tensor_type=Tensor[(128, 16), "f32", ShardLayout(Layout((128, 16), (16, 1)), (S(0), S(0)), units), "smem"]
            )
            cta_only = T.alloc_tensor(
                tensor_type=Tensor[(4, 16), "f32", ShardLayout(Layout((4, 16)), (S(0),), blocks), "smem"]
            )
            thread_only = T.alloc_tensor(
                tensor_type=Tensor[(32, 16), "f32", ShardLayout(Layout((32, 16)), (S(0),), lanes), "smem"]
            )
            swizzled = T.alloc_tensor(
                tensor_type=Tensor[(4, 32, 16), "f32", ShardLayout(layout=ComposedLayout(Swizzle(2, 2, 2), 0, Layout((4, 32, 16), (0, 16, 1))), attrs=(S(0), S(1)), mesh=units), "smem"]
            )
            sliced = T.alloc_tensor(
                tensor_type=Tensor[(2, 32, 16), "f32", ShardLayout(Layout((2, 32, 16)), (B(), S(1)), units[1:2, :]), "smem"]
            )
            sliced_ctas = T.alloc_tensor(
                tensor_type=Tensor[
                    (2, 32, 32), "f32",
                    ShardLayout(layout=Layout((2, 32, 32), (0, 32, 1)), attrs=(S(0), S(1)), mesh=units[1:3, :]),
                    "smem",
                ]
            )
            nested = T.alloc_tensor(
                tensor_type=Tensor[(8, 512), "f32", ShardLayout(layout=Layout(((4, 2), (32, 16)), ((0, 512), (16, 1))), attrs=(S(0), S(2)), mesh=units), "smem"]
            )
            partial = T.alloc_tensor(
                tensor_type=Tensor[(32, 16), "f32", ShardLayout(Layout((32, 16)), (V(), P("sum")), units), "smem"]
            )
            registers = T.alloc_tensor(
                tensor_type=Tensor[(4, 32, 16), "f32", ShardLayout(Layout((4, 32, 16)), (S(0), S(1)), units), "rmem"]
            )

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(kernel, grid=(4, 1, 1), block=(32, 1, 1))


_ROWS = DimVar("rows", 1, 8)


@module(entry="host", target=_CUDA, topologies=(_CTA, _THREAD))
class SymbolicRows:
    units = Mesh((_CTA, _THREAD), layout=((4,), (32,)))

    @prim_func(target=_CUDA, output_count=0)
    def kernel(x: Tensor[(_ROWS,), "f32"]):
        with units:
            buf = T.alloc_tensor(
                tensor_type=Tensor[
                    (4, _ROWS, 32), "f32",
                    ShardLayout(layout=Layout((4, _ROWS, 32), (0, 32, 1)), attrs=(S(0), S(2)), mesh=units),
                    "smem",
                ]
            )

    @prim_func(target=cpu.Target(), output_count=0)
    def host(x: Tensor[(_ROWS,), "f32"]):
        launch(kernel, x, grid=(4, 1, 1), block=(32, 1, 1))


_BLOCKS = DimVar("blocks", 1, 8)
_OTHER = DimVar("other", 1, 8)
_DYNAMIC_CTA = Topology("cta", _BLOCKS)


@module(entry="host", target=_CUDA, topologies=(_DYNAMIC_CTA, _THREAD))
class OtherBlocks:
    units = Mesh((_DYNAMIC_CTA, _THREAD), layout=((_BLOCKS,), (32,)), names=("block", "lane"))
    threads = Mesh((_THREAD,), layout=(32,))

    @prim_func(target=_CUDA, output_count=0)
    def kernel(x: Tensor[(_OTHER,), "f32"]):
        with threads:
            buf = T.alloc_tensor(
                tensor_type=Tensor[
                    (_OTHER, 32, 16), "f32",
                    ShardLayout(layout=Layout((_OTHER, 32, 16), (0, 16, 1)), attrs=(S(0), S(1)), mesh=units),
                    "smem",
                ]
            )

    @prim_func(target=cpu.Target(), output_count=0)
    def host(x: Tensor[(_OTHER,), "f32"]):
        launch(kernel, x, grid=(1, 1, 1), block=(32, 1, 1))
