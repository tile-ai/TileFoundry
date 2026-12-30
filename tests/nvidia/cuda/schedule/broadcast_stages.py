# RUN: roundtrip %s:PaddedStages
# RUN: tilefoundry analyze %s %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=ALIASES --match-full-lines

# ALIASES: $.functions[0].calls[1].memory.buffer_bytes = {{(2[4-9]|[3-9][0-9]|[1-9][0-9]{2,})}}
# ALIASES: $.functions[0].calls[1].memory.offsets length = 2

"""A staged slot whose row stride is zero, so its rows share one address span."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
        topologies=(Topology("cta", 1), Topology("thread", 1)))
class PaddedStages:
    @func
    def gemm(x: Tensor[(2, 3), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                out = tf.zeros(Tensor[(2, 3), "f32"])
                for k in range(2):
                    tile = tf.schedule((x, tf.empty(Tensor[(2, 3), "f32", ((2, 3), (0, 1)), "smem"], buffers=2)), op=T.copy())
                    out = tf.schedule((tile, out), op=T.copy())
                return out
