# RUN: roundtrip %s:WideWorkspace
# RUN: tilefoundry analyze %s:WideWorkspace %t.0.json --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=WIDE --match-full-lines
# RUN: tilefoundry analyze %s:SplitAxis1 %t.1.json --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=AXIS1 --match-full-lines

# WIDE: $.functions[0].calls[0].memory.operands[2].read = 16
# WIDE: $.functions[0].calls[0].memory.operands[2].write = 16
# AXIS1: $.functions[0].calls[0].memory.operands[2].read = 16
# AXIS1: $.functions[0].calls[0].memory.operands[2].write = 16

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_THREAD = Topology("thread", 128)
_TARGET = cuda.Target("nvidia.h200_sxm")
_THREAD_MESH = Mesh((_THREAD,), layout=(128,), names=("t",))


@module(entry="main", target=_TARGET, topologies=(_THREAD,))
class WideWorkspace:
    @func
    def main(
        src: Tensor[(128, 8), "f32", ShardLayout(Layout((128, 8), (8, 1)), (S(0),), _THREAD_MESH), "rmem"],
        dst: Tensor[(1, 8), "f32", ShardLayout(Layout((1, 8), (8, 1)), (B(),), _THREAD_MESH), "rmem"],
        ws: Tensor[(128,), "f32", ShardLayout(Layout((128,), (1,)), (B(),), _THREAD_MESH), "smem"],
    ):
        with Mesh(("thread",), layout=(128,), names=("t",)):
            return tf.schedule((src, dst, ws), op=T.reduce(axes=(0,), keepdim=True, kind=ReduceKind.MEAN))


@module(entry="main", target=_TARGET, topologies=(_THREAD,))
class SplitAxis1:
    @func
    def main(
        src: Tensor[(8, 128), "f32", ShardLayout(Layout((8, 128), (128, 1)), (S(1),), _THREAD_MESH), "rmem"],
        dst: Tensor[(8, 1), "f32", ShardLayout(Layout((8, 1), (1, 1)), (B(),), _THREAD_MESH), "rmem"],
        ws: Tensor[(4,), "f32", ShardLayout(Layout((4,), (1,)), (B(),), _THREAD_MESH), "smem"],
    ):
        with Mesh(("thread",), layout=(128,), names=("t",)):
            return tf.schedule((src, dst, ws), op=T.reduce(axes=(1,), keepdim=True, kind=ReduceKind.MEAN))
