# RUN: execute %s:Launched %s:Reference --writes out
# RUN: execute %s:Called %s:Reference --writes out
# RUN: roundtrip %s:Launched | filecheck %s --check-prefix=PRINTED
# RUN: emit %s:Called | filecheck %s --check-prefix=CALLED
# RUN: not tilefoundry analyze %s:Stated 2>&1 | filecheck %s --check-prefix=STATED
# RUN: not emit %s:OnHost 2>&1 | filecheck %s --check-prefix=HOST

# PRINTED: @prim_func(target={{.*}}, source_file='{{/.*}}/Inputs/runtime/scale.cuh')
# PRINTED-NEXT: def scale(
# PRINTED: ...

# CALLED: #include "{{/.*}}/Inputs/runtime/scale.cuh"
# CALLED-NOT: scale_kernel
# CALLED: called_kernel
# CALLED: ::scale(a_tensor, out_tensor);

# STATED: a prim_func with source_file takes its body from that file; write `...`

# HOST: OnHost.host: a CPU function cannot have a source_file

"""A prim_func whose body is a C++ function, launched by a host or called by a kernel."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_TOPOLOGIES = (Topology("thread", 16),)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class Launched:
    m = Mesh((Topology("thread", 16),), layout=(16,), names=("t",))

    @prim_func(target=_CUDA, source_file="../Inputs/runtime/scale.cuh")
    def scale(a: Tensor[(16, 4), "f32", (16 @ m.t, 4)], out: Tensor[(16, 4), "f32", (16 @ m.t, 4)]): ...

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(16, 4), "f32", (16 @ m.t, 4)], out: Tensor[(16, 4), "f32", (16 @ m.t, 4)]):
        launch(scale, a, out, grid=(1, 1, 1), block=(16, 1, 1), dynamic_smem=256)


@module(entry="host", target=_CUDA, topologies=_TOPOLOGIES)
class Called:
    """The kernel writes ``a`` first, so without the call ``out`` holds ``a``."""

    m = Mesh((Topology("thread", 16),), layout=(16,), names=("t",))

    @prim_func(target=_CUDA, source_file="../Inputs/runtime/scale.cuh")
    def scale(a: Tensor[(16, 4), "f32", (16 @ m.t, 4)], out: Tensor[(16, 4), "f32", (16 @ m.t, 4)]): ...

    @prim_func(target=_CUDA)
    def called(a: Tensor[(16, 4), "f32", (16 @ m.t, 4)], out: Tensor[(16, 4), "f32", (16 @ m.t, 4)]):
        with Mesh((Topology("thread", 16),), layout=(16,), names=("t",)):
            T.copy(a, out)
            scale(a, out)

    @prim_func(target=cpu.Target())
    def host(a: Tensor[(16, 4), "f32", (16 @ m.t, 4)], out: Tensor[(16, 4), "f32", (16 @ m.t, 4)]):
        launch(called, a, out, grid=(1, 1, 1), block=(16, 1, 1), dynamic_smem=256)


@module(entry="scale", target=_CUDA)
class Stated:
    @prim_func(target=_CUDA, source_file="../Inputs/runtime/scale.cuh")
    def scale(a: Tensor[(16, 4), "f32"], out: Tensor[(16, 4), "f32"]):
        T.copy(a, out)


@module(entry="host", target=_CUDA)
class OnHost:
    @prim_func(target=cpu.Target(), source_file="../Inputs/runtime/scale.cuh")
    def host(a: Tensor[(16, 4), "f32"], out: Tensor[(16, 4), "f32"]): ...


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(a: Tensor[(16, 4), "f32"]):
        return a + a
