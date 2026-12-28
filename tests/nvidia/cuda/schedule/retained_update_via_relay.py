# RUN: analyze %s --details allocations | filecheck %s --check-prefix=ALIASES --match-full-lines

# ALIASES: details["InplaceOutputUpdate.gemm"].result.address_alias.is_identity = true
# ALIASES: details["InplaceOutputUpdate.gemm"].result.address_alias.target = "out"
# ALIASES: details["InplaceOutputUpdate.update"].updated.address_alias.is_identity = true
# ALIASES: details["InplaceOutputUpdate.update"].updated.address_alias.target = "out"
# ALIASES: details["InplaceOutputUpdate.update"].updated.aliases.INSERT_SLICE[0].is_identity = true
# ALIASES: details["InplaceOutputUpdate.update"].updated.aliases.INSERT_SLICE[0].target = "out_3"
# ALIASES: functions[0].calls[0].memory.buffer_bytes = null
# ALIASES: functions[0].calls[0].memory.offsets = []
# ALIASES: functions[2].calls[2].memory.buffer_bytes = null
# ALIASES: functions[2].calls[2].memory.offsets = []

"""Reach the retained callee update through a relay function."""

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
            return result
