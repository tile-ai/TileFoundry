"""A detached tuple projection used to exercise source diagnostics."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="project",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class TupleProjectionDiagnostic:
    @func
    def project(x: Tensor[(1, 8), "f32"]) -> Tensor[(1, 1), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("unit",)) as _mesh:
            pair = tf.topk(x, k=1, axis=-1)
        values, indices = pair
        return values

# RUN: as_script %s:TupleProjectionDiagnostic | filecheck %s
# CHECK: @module(entry="project", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
# CHECK: class TupleProjectionDiagnostic:
# CHECK: @func
# CHECK: def project(
# CHECK: x: Tensor[(1, 8), "f32"]
# CHECK: ) -> Tensor[(1, 1), "f32"]:
# CHECK: with Mesh(("cta",), layout=(1,), names=("unit",)) as cta:
# CHECK: pair = tf.topk(x, k=1)
# CHECK: values = pair[0]
# CHECK: return values
