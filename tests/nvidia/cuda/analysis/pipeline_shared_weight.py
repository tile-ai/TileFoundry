# RUN: roundtrip %s:SharedWeight
# RUN: tilefoundry analyze %s:SharedWeight %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: json_facts %t.analysis1.json --key /source | filecheck %s --check-prefix=CASE0_SOURCE
# CASE0_SOURCE: x: Tensor[(4, 8), "f32", (4, 8) @ gpu[:1]],
# CASE0_SOURCE: shared: Tensor[(8, 8), "f32"],
# CASE0_SOURCE: w1: Tensor[(8, 16), "f32", (8, 16) @ gpu[1:]]

# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1280
# CASE0: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 768
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0: $.functions[0].function_records.memory.peaks[1].persistent_bytes = 0

"""Two pipeline stages beside a value every GPU holds."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=2)
gpu = Topology("gpu", 2)


@module(entry="forward", target=target, topologies=(gpu, Topology("cta", 1)))
class SharedWeight:
    mesh = Mesh(("gpu",), (2,), names=("pp",))

    @func
    def forward(
        x: Tensor[(4, 8), "f32", (4, 8) @ mesh[0], "gmem"],
        w0: Tensor[(8, 8), "f32", (8, 8) @ mesh[0], "gmem"],
        shared: Tensor[(8, 8), "f32", (8, 8), "gmem"],
        w1: Tensor[(8, 16), "f32", (8, 16) @ mesh[1], "gmem"],
    ):
        with mesh:
            with Mesh(mesh[0], layout=(1,), names=("s",)) as _s0:
                h = tf.matmul(x, w0)
            moved = tf.reshard(h, (4, 8) @ mesh[1], "gmem")
            with Mesh(mesh[1], layout=(1,), names=("s",)) as _s1:
                y = tf.matmul(moved, w1)
            scaled = shared * 2.0
            return y, scaled
