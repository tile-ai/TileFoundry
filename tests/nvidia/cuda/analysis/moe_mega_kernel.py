# RUN: analyze %s:MoEMegaKernel.experts --cli-source %s:MoEMegaKernel.experts | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:MoEMegaKernel.routed_expert --cli-source %s:MoEMegaKernel.routed_expert | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:MoEMegaKernel.shared_expert --cli-source %s:MoEMegaKernel.shared_expert | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 92160,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: },
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 30976,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "functions": [
# CASE2: {
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 33280,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

"""Two same-Module experts on disjoint slices of one CTA topology."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
_CTA = (Topology("cta", 132),)


@module(entry="experts", target=_H200, topologies=_CTA)
class MoEMegaKernel:
    """Two same-Module experts on disjoint slices of one CTA topology.

    Each branch names its slice with a nested ``Mesh`` scope and reshards into
    it, so the slice reaches the branch primitive's result type rather than
    staying a lexical scope nothing recorded. Each reshards back to the whole
    topology outside its slice, so the two values the join consumes are placed
    the same way and their combination means something.
    """

    @func
    def routed_expert(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            with cta[:120] as routed:
                local = tf.reshard(tokens, (120 @ routed.tile, 64), "gmem")
                placed = tf.relu(local)
            return tf.reshard(placed, (120, 64), "gmem")

    @func
    def shared_expert(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as cta:
            with cta[120:] as shared:
                local = tf.reshard(tokens, (120 @ shared.tile, 64), "gmem")
                placed = tf.square(local)
            return tf.reshard(placed, (120, 64), "gmem")

    @func
    def experts(tokens: Tensor[(120, 64), "f32"]):
        with Mesh(("cta",), layout=(132,), names=("tile",)) as _whole:
            return tf.add(routed_expert(tokens), shared_expert(tokens))
