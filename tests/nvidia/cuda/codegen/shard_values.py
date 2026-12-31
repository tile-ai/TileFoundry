# RUN: roundtrip %s:Shards
# RUN: emit %s:Shards | filecheck %s
# CHECK: __shared__ __align__(128) float stage_{{[0-9]+}}_buf[512];
# CHECK: __shared__ __align__(128) float split_{{[0-9]+}}_buf[1024];
# CHECK-NEXT: {{.*}}tilefoundry::make_mesh_from_layout<tilefoundry::TopologyLevel::cta, tilefoundry::TopologyLevel::thread>(cute::make_composed_layout(cute::identity{}, cute::Int<32>{},

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_TOPS = (Topology("cta", 4), Topology("thread", 32))


@module(topologies=_TOPS)
class Device:
    units = Mesh(_TOPS, layout=Layout(((4,), (32,)), ((32,), (1,))), names=("c", "t"))

    @prim_func(target=_CUDA)
    def run(out: Tensor[(4, 32, 16), "f32"]):
        with units:
            stage = T.alloc_tensor(tensor_type=Tensor[(32, 16), "f32", ShardLayout(Layout((32, 16), (16, 1)), (B(), S(0)), units), "smem"])
            split = T.alloc_tensor(tensor_type=Tensor[(4, 32, 16), "f32", ShardLayout(Layout((4, 32, 16), (512, 16, 1)), (S(0), S(1)), units[1:3, :]), "smem"])


@module(entry="host", target=_CUDA)
class Shards:
    device = Device

    @prim_func(target=cpu.Target())
    def host(out: Tensor[(4, 32, 16), "f32"]):
        launch(device.run, out, grid=(4, 1, 1), block=(32, 1, 1))
