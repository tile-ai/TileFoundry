# RUN: roundtrip %s:NineBools.read
# RUN: tilefoundry analyze %s:NineBools.read %t.json --memory --json
# RUN: json_facts %t.json | filecheck %s --match-full-lines

# CHECK: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 2

"""Nine bools are read as two whole bytes, not ceil(9/8) rounded down."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="read", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class NineBools:
    @func
    def read(x: Tensor[(9,), "bool"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            return tf.reshard(x, (9,), "rmem")
