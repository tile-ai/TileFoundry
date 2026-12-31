# RUN: roundtrip %s:InplaceOutputUpdate
# RUN: not tilefoundry schedule finalize %s %t.placement.py 2>&1 | filecheck %s --check-prefix=PLACED
# PLACED: return leaf () cannot be placed on its output
# RUN: tilefoundry analyze %s %t.analysis1.json --memory --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=ALIASES --match-full-lines

# ALIASES-DAG: $.functions[0].calls[0].memory.offsets[0] = {{[0-9]+}}
# ALIASES-DAG: $.functions[2].calls[2].memory.buffer_bytes = null
# ALIASES-DAG: $.functions[2].calls[2].memory.offsets = []
# ALIASES-DAG: $.functions[2].calls[2].memory.operands[0].name = "out"
# ALIASES-DAG: $.functions[2].calls[2].memory.operands[3].write = 16

"""Return the output beside the callee update, reached through a relay."""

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
    def relay(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        result = update(out, x)
        return result

    @func
    def gemm(out: Tensor[(2, 4), "f32"], x: Tensor[(1, 4), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            result = relay(out, x)
            return result, out
