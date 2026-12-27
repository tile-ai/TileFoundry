# RUN: analyze %s:SharedWeight --cli-source %s:SharedWeight --details scopes | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "details": {
# CASE0: "SharedWeight.forward": {
# CASE0: "owners": {
# CASE0: "shared": {
# CASE0-NEXT: "gpu": null
# CASE0-NEXT: }
# CASE0: "w1": {
# CASE0-NEXT: "gpu": [
# CASE0-NEXT: 1{{$}}
# CASE0-NEXT: ]
# CASE0-NEXT: }
# CASE0: "x": {
# CASE0-NEXT: "gpu": [
# CASE0-NEXT: 0{{$}}
# CASE0-NEXT: ]
# CASE0-NEXT: }
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1280,
# CASE0: "persistent_bytes": 768{{$}}
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 0,
# CASE0: "persistent_bytes": 0{{$}}
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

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
