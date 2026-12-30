from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="read", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class RuntimeStart:
    @func
    def read(x: Tensor[(16,), "f32"], start: Tensor[(), "i64"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            result = tf.zeros(Tensor[(4,), "f32", (4,), "rmem"])
            for n in range(start, 4):
                result = tf.reshard(x[n * 4 : n * 4 + 4], (4,), "rmem")
            return result

# RUN: roundtrip %s:RuntimeStart
# RUN: not tilefoundry analyze %s %t --memory 2>&1 | filecheck %s
# CHECK: loop 'n' takes its start from 'start'
# CHECK-SAME: analysis needs a literal start or a stated value range
