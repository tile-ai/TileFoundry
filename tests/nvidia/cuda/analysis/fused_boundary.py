# RUN: roundtrip %s:FusedBoundary.root
# RUN: tilefoundry analyze %s:FusedBoundary.root %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:FusedBoundary.stage %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:Inner.run %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: tilefoundry analyze %s:Inner.scale %t.analysis4.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis4.json | filecheck %s --check-prefix=CASE3 --match-full-lines
# RUN: json_facts %t.analysis2.json --key /source | filecheck %s --check-prefix=SCOPES

# SCOPES: def stage(
# SCOPES:     with {{.*}}:
# SCOPES-NEXT:         with Mesh(("thread",), layout=(32,)

# CASE0: $.functions[0].function_records.memory.peaks length = 3
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 48
# CASE0: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32

# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "smem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64

# CASE2: $.functions[0].function_records.memory.peaks length = 1
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "rmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 32

# CASE3: $.functions[0].function_records.memory.peaks length = 1
# CASE3: $.functions[0].function_records.memory.peaks[0].memory_level = "rmem"
# CASE3: $.functions[0].function_records.memory.peaks[0].peak_bytes = 256

"""Three call edges share one recursively matched boundary contract."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8), Topology("thread", 32)),
)
class Inner:
    mesh = Mesh(("cta",), (8,), names=("b",))

    @func
    def scale(
        x: Tensor[(8, 8), "bf16", None, "rmem"],
        w: Tensor[(8, 8), "bf16", None, "umat"],
    ):
        with mesh:
            return tf.mul(x, w)

    @func
    def run(x: Tensor[(8, 8 @ mesh.b), "bf16", "rmem"]):
        with mesh:
            return scale(x, x)


@module(
    entry="root",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 8), Topology("thread", 32)),
)
class FusedBoundary:
    mesh = Mesh(("cta",), (8,), names=("b",))

    inner = Inner

    @func
    def stage(x: Tensor[(8 @ mesh.b, 8), "f32", "smem"]):
        with mesh:
            with Mesh(("thread",), (32,), names=("t",)) as _t:
                return tf.add(x, x)

    @func
    def root(x: Tensor[(8, 8), "f32"]):
        with mesh:
            a = tf.reshard(x, (8 @ mesh.b, 8), "smem")
            y = stage(a)
            b = tf.reshard(
                tf.cast(y, dtype="bf16"), (8, 8 @ mesh.b), "rmem"
            )
            z = inner(b)
            return tf.reshard(tf.cast(z, dtype="f32"), (8, 8), "gmem")
