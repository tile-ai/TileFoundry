# RUN: roundtrip %s:RegionBoundaries


# RUN: analyze %s:RegionBoundaries.helper --cli-source %s:RegionBoundaries.helper | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:RegionBoundaries.run --cli-source %s:RegionBoundaries.run | filecheck %s --check-prefix=CASE1

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 64,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 32,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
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
# CASE1-NEXT: "peak_bytes": 96,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 32,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "smem",
# CASE1-NEXT: "peak_bytes": 32,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: },
# CASE1: ],

"""Every legal region-boundary shape in one program, priced and round-tripped."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="run",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 2), Topology("thread", 4)),
)
class RegionBoundaries:
    @func
    def helper(x: Tensor[(8,), "f32"]):
        """A callee with its own thread region, called inside a CTA region."""
        with Mesh(("thread",), (4,), names=("t",)) as m:
            r = tf.reshard(x, (8 @ m.t,), "rmem")
            p = tf.reshard(r * 2.0, (8,), "gmem")
        return p

    @func
    def run(x: Tensor[(8,), "f32"]):
        with Mesh(("thread",), (4,), names=("t",)) as m:
            r = tf.reshard(x, (8 @ m.t,), "rmem")
            v2 = tf.reshard(r * 2.0, (8,), "gmem")
        with Mesh(("cta",), (2,), names=("c",)) as _c:
            a = helper(x)
            t = v2
            b = tf.reshard(t, (8,), "smem")
        with Mesh(("cta",), (2,), names=("c2",)) as _c2:
            with Mesh(("thread",), (4,), names=("t2",)) as m2:
                held = tf.reshard(v2, (8 @ m2.t2,), "rmem")
                y = tf.reshard(held + 1.0, (8,), "gmem")
                return a, b, y
