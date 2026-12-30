# RUN: roundtrip %s:InplaceOutputUpdate
# RUN: tilefoundry analyze %s %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=ALIASES --match-full-lines
# RUN: json_facts %t.analysis1.json --key /source | filecheck %s --check-prefix=ALIASES_SOURCE
# ALIASES_SOURCE: out[1:3, :]

# ALIASES: $.functions[0].calls[1].memory.buffer_bytes = null
# ALIASES: $.functions[0].calls[1].memory.offsets = []

"""Pass a window of a larger output to the retained callee update."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="gemm", target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1), Topology("thread", 32)),
)
class InplaceOutputUpdate:
    @func
    def update(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                row = tf.schedule((x, tf.empty(Tensor[(1, 4), "f32", (1, 4), "rmem"])), op=T.copy())
                updated = tf.insert_slice(out, row, (1, 0))
                return updated

    @func
    def gemm(out: Tensor[(3, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            result = update(out[1:3, :], x)
            return result
