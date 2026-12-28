# RUN: not tilefoundry analyze %s 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s --dim chunks=8 | filecheck %s --check-prefix=BOUND

# UNBOUND: chunks is declared as [1, 32]; bind it with --dim chunks=EXTENT
# BOUND: for n in range(2, 4, 1):

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

NC = DimVar("chunks", 1, 32)


@module(entry="read", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 4),))
class SymbolicStart:
    @func
    def read(x: Tensor[(16,), "f32"]):
        with Mesh(("cta",), layout=(4,), names=("t",)) as _cta:
            result = tf.zeros(Tensor[(4,), "f32", (4,), "rmem"])
            for n in range(16 // NC, 4):
                result = tf.reshard(x[n * 4 : n * 4 + 4], (4,), "rmem")
            return result
