# RUN: roundtrip %s:VaryingNewMakesAPlainCacheVarying
# RUN: tilefoundry analyze %s:VaryingNewMakesAPlainCacheVarying | filecheck %s --check-prefix=TYPE0


# TYPE0: result =
# TYPE0: # Tensor[(1, 8, 2, 4), "bf16", ShardLayout( layout=Layout((1, 8, 2, 4), (0, 8, 4, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 2),), layout=(2,), names=("g",)), )]{{$}}
# TYPE0-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm', device_count=2))
class VaryingNewMakesAPlainCacheVarying:
    gpu = Mesh((Topology('gpu', 2),), layout=(2,), names=('g',))

    @func
    def run(x0: Tensor[(1, 8, 2, 4), 'bf16'], x1: Tensor[(), 'i32'], x2: Tensor[(), 'i32'], x3: Tensor[(1, 2, 2, 4), 'bf16', (1, 2, 2, 4) @ {gpu.g @ V()}]):
        result = tf.cache_update(x0, x1, x2, x3)
        return result
