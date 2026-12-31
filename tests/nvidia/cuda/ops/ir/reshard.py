# RUN: roundtrip %s:HighToLowDynamicBareAxisMaterializesPerInstance
# RUN: tilefoundry analyze %s:HighToLowDynamicBareAxisMaterializesPerInstance --dim seq_len=3 | filecheck %s --check-prefix=TYPE0

# TYPE0: result =
# TYPE0: # Tensor[(1, 3, 32, 128), "f32", ShardLayout( layout=Layout((1, 3, 32, 128), (0, 512, 0, 1)), attrs=(S(2),), mesh=Mesh((Topology("cta", 8),), layout=(8,)), ), "rmem"]{{$}}
# TYPE0-NEXT: return result

# RUN: tilefoundry analyze %s:HighToLowSugarMaterializesPerInstance | filecheck %s --check-prefix=TYPE1

# TYPE1: with Mesh((Topology("thread", 4),), layout=(4,), names=("t",)) as [[MESH:[a-z_][a-z0-9_]*]]:
# TYPE1: result =
# TYPE1: # Tensor[(2, 4, 128), "f32", ((2, 4 @ [[MESH]].t, 128), (128, 0, 1)), "rmem"]{{$}}
# TYPE1-NEXT: return result

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.dsl import storage
from tilefoundry_nvidia import cuda

_N = DimVar("seq_len", 1, 3)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class HighToLowDynamicBareAxisMaterializesPerInstance:
    @func
    def run(x0: Tensor[(1, _N, 32, 128), "f32"]):
        result = tf.reshard(
            x0,
            layout=ShardLayout(
                layout=Layout((1, _N, 32, 128)),
                attrs=(S(2),),
                mesh=Mesh((Topology("cta", 8),), layout=(8,)),
            ),
            storage="rmem",
        )
        return result


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class HighToLowSugarMaterializesPerInstance:
    @func
    def run(x0: Tensor[(2, 4, 128), "f32"]):
        with Mesh((Topology("thread", 4),), layout=(4,), names=("t",)) as m:
            result = tf.reshard(x0, (2, 4 @ m.t, 128), storage.rmem)
            return result
