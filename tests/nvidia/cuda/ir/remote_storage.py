# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: smem is not accessible on mesh axis 'c' of topology 'cta'

"""Shared memory of another CTA has no address, so no coord on a CTA axis selects it."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="device", target=cuda.Target("nvidia.h200_sxm"))
class RemoteSharedMemory:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"))
    def device(x: Tensor[(4, 32), "f32"], out: Tensor[(32,), "f32"]):
        with Mesh((Topology("cta", 4), Topology("thread", 32)), layout=(4, 32), names=("c", "t")) as m:
            held = T.alloc_tensor(Tensor[(4, 32), "f32", (4 @ m.c, 32 @ m.t), "smem"])
            part = T.remote(held, (0,), axes=("c",))
            written = T.tensor_view(T.ptr_of(out), layout=(32 @ m.t,))
            T.copy(part, written)
