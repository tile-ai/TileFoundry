# RUN: not emit %s:Static 2>&1 | filecheck %s
# RUN: not emit %s:Dynamic 2>&1 | filecheck %s
# CHECK: ValueError: register axis 0: each unit holds {{.*}} elements of this split axis in one register

"""A register layout that gives one unit several rows at one step is refused, static or not."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
M = DimVar("M", 1, 64)


def fill(ctas):
    """A kernel that holds its three rows of ``3 * ctas`` in one register mode."""
    shape = (3 * ctas, 64)
    rows = Layout(shape, (64, 1))

    @module(entry="host", target=_CUDA)
    class Fill:
        @prim_func(target=_CUDA)
        def run(x: Tensor[shape, "f32"], out: Tensor[(ctas,), "f32"]):
            with Mesh((Topology("cta", ctas), Topology("thread", 32)), layout=Layout((ctas, 32), (32, 1))) as units:
                held = T.alloc_tensor(tensor_type=Tensor[shape, "f32", ShardLayout(rows, (S(0), S(1)), units), "rmem"])
                T.fill(held, 0.0)

        @prim_func(target=cpu.Target())
        def host(x: Tensor[shape, "f32"], out: Tensor[(ctas,), "f32"]):
            launch(run, x, out, grid=(shape_of(out, axis=0), 1, 1), block=(32, 1, 1))

    return Fill


Static = fill(4)
Dynamic = fill(M)
