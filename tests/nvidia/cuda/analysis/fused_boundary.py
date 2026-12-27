# RUN: analyze %s:FusedBoundary.root --cli-source %s:FusedBoundary.root | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:FusedBoundary.stage --cli-source %s:FusedBoundary.stage | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:Inner.run --cli-source %s:Inner.run | filecheck %s --check-prefix=CASE2
# RUN: analyze %s:Inner.scale --cli-source %s:Inner.scale | filecheck %s --check-prefix=CASE3

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 512,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 48,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 32,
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
# CASE1: "memory_level": "smem",
# CASE1-NEXT: "peak_bytes": 64,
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
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 32,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: },
# CASE2: ],

# CASE3: "allocation_over_bound": [],
# CASE3: "functions": [
# CASE3: {
# CASE3: "function_records": {
# CASE3: "memory": {
# CASE3: "peaks": [
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "rmem",
# CASE3-NEXT: "peak_bytes": 256,
# CASE3: }
# CASE3-NOT: "memory_level":
# CASE3: ],
# CASE3: },
# CASE3: },
# CASE3: }
# CASE3: ],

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
