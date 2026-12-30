# RUN: roundtrip %s:Unhandled
# RUN: not emit %s:Unhandled 2>&1 | filecheck %s
# CHECK: no codegen handler for SoftMax on cuda.Target

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

GPU = cuda.Target("nvidia.h200_sxm")


@module(entry="host", target=GPU, topologies=(Topology("thread", 32),))
class Unhandled:
    @prim_func(target=GPU)
    def device(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        with Mesh(("thread",), layout=(32,)) as _t:
            z = tf.softmax(x, axis=0)
            T.copy(z, y)

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(32,), "f32"], y: Tensor[(32,), "f32"]):
        launch(device, x, y, grid=(1, 1, 1), block=(32, 1, 1))
