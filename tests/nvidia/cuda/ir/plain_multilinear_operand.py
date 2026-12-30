# RUN: roundtrip %s:BroadcastAcrossThreadAndGpu
# RUN: tilefoundry analyze %s:BroadcastAcrossThreadAndGpu | filecheck %s
# RUN: tilefoundry analyze %s:BroadcastAcrossGpuAndThread | filecheck %s
# CHECK: result = tf.add(partial, plain)  # Tensor[(8,), "f32", ShardLayout( layout=Layout((8,), (1,)), attrs=(P("max"), P("max")), mesh=Mesh((Topology("gpu", 2), Topology("thread", 2)), layout=(2, 2)), ), "smem"]{{$}}
# CHECK-NEXT: return result

"""A plain layout reads Broadcast on each topology of a Partial layout."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_THREAD = Topology("thread", 2)
_GPU = Topology("gpu", 2)
_TARGET = cuda.Target("nvidia.h200_sxm")
_ADDRESS = Layout((8,), (1,))
_THREAD_GPU = Mesh((_THREAD, _GPU), layout=(2, 2))
_GPU_THREAD = Mesh((_GPU, _THREAD), layout=(2, 2))


@module(entry="run", target=_TARGET, topologies=(_GPU, _THREAD))
class BroadcastAcrossThreadAndGpu:
    @func
    def run(
        partial: Tensor[(8,), "f32", ShardLayout(_ADDRESS, (P("max"), P("max")), _THREAD_GPU), "smem"],
        plain: Tensor[(8,), "f32", _ADDRESS, "smem"],
    ):
        result = tf.add(partial, plain)
        return result


@module(entry="run", target=_TARGET, topologies=(_GPU, _THREAD))
class BroadcastAcrossGpuAndThread:
    @func
    def run(
        partial: Tensor[(8,), "f32", ShardLayout(_ADDRESS, (P("max"), P("max")), _GPU_THREAD), "smem"],
        plain: Tensor[(8,), "f32", _ADDRESS, "smem"],
    ):
        result = tf.add(partial, plain)
        return result
