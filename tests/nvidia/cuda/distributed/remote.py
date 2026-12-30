# RUN: roundtrip %s:Pull
# RUN: execute %s:Pull %s:Swapped --writes out
# RUN: execute %s:Push %s:Swapped --writes out
# RUN: execute %s:PullColumns %s:SwappedColumns --writes out
# RUN: emit %s:Pull | filecheck %s
# CHECK: if (a.shape().size() <= 2) throw std::runtime_error("tilefoundry: argument 'a' must be a ShardTensor");
# CHECK: pull_launch(tilefoundry_gpu_unit_id, a.data_ptr(), static_cast<long long>(a.strides()[2]), out.data_ptr()

"""A C++ kernel reads and writes the part of a tensor that the other card holds.

``S`` is the distance between the parts of two cards, in elements. The Tensor carries it.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm", device_count=2)
_TOPOLOGIES = (Topology("gpu", 2), Topology("cta", 4), Topology("thread", 16))
S = DimVar("S", 1, 2**40)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class Pull:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/ring.cuh")
    def pull(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
    ):
        launch(pull, a, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class Push:
    m = Mesh(_TOPOLOGIES, layout=(2, 4, 16), names=("g", "c", "t"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/ring.cuh")
    def push(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (0, 64, 4, 1))],
        out: Tensor[(128, 4), "f32", ((2 @ m.g, 4 @ m.c, 16 @ m.t, 4), (S, 64, 4, 1))],
    ):
        launch(push, a, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class PullColumns:
    """Two mesh axes of the cards: ``x`` splits the rows once, ``y`` splits the columns in two."""

    m = Mesh(_TOPOLOGIES, layout=((1, 2), 4, 16), names=("x", "y", "c", "t"))

    @prim_func(target=_CUDA, source_file="../Inputs/distributed/ring.cuh")
    def pull_columns(
        a: Tensor[(64, 8), "f32", ((1 @ m.x, 4 @ m.c, 16 @ m.t, 2 @ m.y, 4), (0, 64, 4, S, 1))],
        out: Tensor[(64, 8), "f32", ((1 @ m.x, 4 @ m.c, 16 @ m.t, 2 @ m.y, 4), (0, 64, 4, 0, 1))],
    ): ...

    @prim_func(target=cpu.Target())
    def host(
        a: Tensor[(64, 8), "f32", ((1 @ m.x, 4 @ m.c, 16 @ m.t, 2 @ m.y, 4), (0, 64, 4, S, 1))],
        out: Tensor[(64, 8), "f32", ((1 @ m.x, 4 @ m.c, 16 @ m.t, 2 @ m.y, 4), (0, 64, 4, 0, 1))],
    ):
        launch(pull_columns, a, out, grid=(4, 1, 1), block=(16, 1, 1))


@module(entry="run", target=cpu.Target())
class Swapped:
    @func
    def run(a: Tensor[(128, 4), "f32"]):
        return tf.concat([a[64:128, 0:4], a[0:64, 0:4]], axis=0)


@module(entry="run", target=cpu.Target())
class SwappedColumns:
    @func
    def run(a: Tensor[(64, 8), "f32"]):
        return tf.concat([a[0:64, 4:8], a[0:64, 0:4]], axis=1)
