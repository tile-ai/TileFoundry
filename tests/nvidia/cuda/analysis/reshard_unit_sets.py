# RUN: analyze %s:OneToAll --cli-source %s:OneToAll | filecheck %s --check-prefix=CASE0

# RUN: analyze %s:SameUnits | filecheck %s --check-prefix=ROUTE0

# RUN: analyze %s:AllToOne | filecheck %s --check-prefix=ROUTE1

# RUN: analyze %s:SplitToBroadcast | filecheck %s --check-prefix=ROUTE2

# RUN: analyze %s:OneToAll | filecheck %s --check-prefix=ROUTE3

# RUN: analyze %s:ShiftedPair | filecheck %s --check-prefix=ROUTE4

# RUN: analyze %s:SplitToDisjointPair | filecheck %s --check-prefix=ROUTE5

# RUN: analyze %s:StageColumns | filecheck %s --check-prefix=ROUTE6

# RUN: analyze %s:ScaledHandoff | filecheck %s --check-prefix=ROUTE7

# ROUTE7: "functions": [
# ROUTE7: {
# ROUTE7: "calls": [
# ROUTE7: {
# ROUTE7: "memory": {
# ROUTE7: "communication": {
# ROUTE7: "gpu": {
# ROUTE7: "logical": {
# ROUTE7: "read": 128,
# ROUTE7: },
# ROUTE7: "per_unit": [
# ROUTE7: {
# ROUTE7: "read": 128,
# ROUTE7: },
# ROUTE7: ],
# ROUTE7: "total": {
# ROUTE7: "read": 128,
# ROUTE7: }
# ROUTE7: }
# ROUTE7: },
# ROUTE7: "traffic": {
# ROUTE7: "gmem": {
# ROUTE7: "logical": {
# ROUTE7: "read": 128,
# ROUTE7: },
# ROUTE7: "per_unit": [
# ROUTE7: {
# ROUTE7: "read": 128,
# ROUTE7: },
# ROUTE7: ],
# ROUTE7: "total": {
# ROUTE7: "read": 128,
# ROUTE7: }
# ROUTE7: }
# ROUTE7: }
# ROUTE7: },
# ROUTE7: "value": "moved:{{[0-9]+}}"
# ROUTE7: }
# ROUTE7: ],
# ROUTE7: }
# ROUTE7: ],

# ROUTE6: "functions": [
# ROUTE6: {
# ROUTE6: "calls": [
# ROUTE6: {
# ROUTE6: "memory": {
# ROUTE6: "communication": {
# ROUTE6: "gpu": {
# ROUTE6: "logical": {
# ROUTE6: "read": 256,
# ROUTE6: },
# ROUTE6: "per_unit": [
# ROUTE6: {
# ROUTE6: "read": 128,
# ROUTE6: },
# ROUTE6: ],
# ROUTE6: "total": {
# ROUTE6: "read": 256,
# ROUTE6: }
# ROUTE6: }
# ROUTE6: },
# ROUTE6: "traffic": {
# ROUTE6: "gmem": {
# ROUTE6: "logical": {
# ROUTE6: "read": 128,
# ROUTE6: },
# ROUTE6: "per_unit": [
# ROUTE6: {
# ROUTE6: "read": 128,
# ROUTE6: },
# ROUTE6: ],
# ROUTE6: "total": {
# ROUTE6: "read": 256,
# ROUTE6: }
# ROUTE6: }
# ROUTE6: }
# ROUTE6: },
# ROUTE6: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE6: }
# ROUTE6: ],
# ROUTE6: }
# ROUTE6: ],

# ROUTE5: "functions": [
# ROUTE5: {
# ROUTE5: "calls": [
# ROUTE5: {
# ROUTE5: "memory": {
# ROUTE5: "communication": {
# ROUTE5: "gpu": {
# ROUTE5: "logical": {
# ROUTE5: "read": 128,
# ROUTE5: },
# ROUTE5: "per_unit": [
# ROUTE5: {
# ROUTE5: "read": 64,
# ROUTE5: },
# ROUTE5: ],
# ROUTE5: "total": {
# ROUTE5: "read": 128,
# ROUTE5: }
# ROUTE5: }
# ROUTE5: },
# ROUTE5: "traffic": {
# ROUTE5: "gmem": {
# ROUTE5: "logical": {
# ROUTE5: "read": 128,
# ROUTE5: },
# ROUTE5: "per_unit": [
# ROUTE5: {
# ROUTE5: "read": 64,
# ROUTE5: },
# ROUTE5: ],
# ROUTE5: "total": {
# ROUTE5: "read": 128,
# ROUTE5: }
# ROUTE5: }
# ROUTE5: }
# ROUTE5: },
# ROUTE5: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE5: }
# ROUTE5: ],
# ROUTE5: }
# ROUTE5: ],

# ROUTE4: "functions": [
# ROUTE4: {
# ROUTE4: "calls": [
# ROUTE4: {
# ROUTE4: "memory": {
# ROUTE4: "communication": {
# ROUTE4: "gpu": {
# ROUTE4: "logical": {
# ROUTE4: "read": 128,
# ROUTE4: },
# ROUTE4: "per_unit": [
# ROUTE4: {
# ROUTE4: "read": 128,
# ROUTE4: },
# ROUTE4: ],
# ROUTE4: "total": {
# ROUTE4: "read": 128,
# ROUTE4: }
# ROUTE4: }
# ROUTE4: },
# ROUTE4: "traffic": {
# ROUTE4: "gmem": {
# ROUTE4: "logical": {
# ROUTE4: "read": 128,
# ROUTE4: },
# ROUTE4: "per_unit": [
# ROUTE4: {
# ROUTE4: "read": 128,
# ROUTE4: },
# ROUTE4: ],
# ROUTE4: "total": {
# ROUTE4: "read": 128,
# ROUTE4: }
# ROUTE4: }
# ROUTE4: }
# ROUTE4: },
# ROUTE4: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE4: }
# ROUTE4: ],
# ROUTE4: }
# ROUTE4: ],

# ROUTE3: "functions": [
# ROUTE3: {
# ROUTE3: "calls": [
# ROUTE3: {
# ROUTE3: "memory": {
# ROUTE3: "communication": {
# ROUTE3: "gpu": {
# ROUTE3: "logical": {
# ROUTE3: "read": 384,
# ROUTE3: },
# ROUTE3: "per_unit": [
# ROUTE3: {
# ROUTE3: "read": 128,
# ROUTE3: },
# ROUTE3: ],
# ROUTE3: "total": {
# ROUTE3: "read": 384,
# ROUTE3: }
# ROUTE3: }
# ROUTE3: },
# ROUTE3: "traffic": {
# ROUTE3: "gmem": {
# ROUTE3: "logical": {
# ROUTE3: "read": 128,
# ROUTE3: },
# ROUTE3: "per_unit": [
# ROUTE3: {
# ROUTE3: "read": 128,
# ROUTE3: },
# ROUTE3: ],
# ROUTE3: "total": {
# ROUTE3: "read": 384,
# ROUTE3: }
# ROUTE3: }
# ROUTE3: }
# ROUTE3: },
# ROUTE3: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE3: }
# ROUTE3: ],
# ROUTE3: }
# ROUTE3: ],

# ROUTE2: "functions": [
# ROUTE2: {
# ROUTE2: "calls": [
# ROUTE2: {
# ROUTE2: "memory": {
# ROUTE2: "communication": {
# ROUTE2: "gpu": {
# ROUTE2: "logical": {
# ROUTE2: "read": 96,
# ROUTE2: },
# ROUTE2: "per_unit": [
# ROUTE2: {
# ROUTE2: "read": 96,
# ROUTE2: },
# ROUTE2: ],
# ROUTE2: "total": {
# ROUTE2: "read": 384,
# ROUTE2: }
# ROUTE2: }
# ROUTE2: },
# ROUTE2: "traffic": {
# ROUTE2: "gmem": {
# ROUTE2: "logical": {
# ROUTE2: "read": 128,
# ROUTE2: },
# ROUTE2: "per_unit": [
# ROUTE2: {
# ROUTE2: "read": 32,
# ROUTE2: },
# ROUTE2: ],
# ROUTE2: "total": {
# ROUTE2: "read": 128,
# ROUTE2: }
# ROUTE2: }
# ROUTE2: }
# ROUTE2: },
# ROUTE2: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE2: }
# ROUTE2: ],
# ROUTE2: }
# ROUTE2: ],

# ROUTE1: "functions": [
# ROUTE1: {
# ROUTE1: "calls": [
# ROUTE1: {
# ROUTE1: "memory": {
# ROUTE1: "communication": {},
# ROUTE1: "traffic": {}
# ROUTE1: },
# ROUTE1: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE1: }
# ROUTE1: ],
# ROUTE1: }
# ROUTE1: ],

# ROUTE0: "functions": [
# ROUTE0: {
# ROUTE0: "calls": [
# ROUTE0: {
# ROUTE0: "memory": {
# ROUTE0: "communication": {},
# ROUTE0: "traffic": {}
# ROUTE0: },
# ROUTE0: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# ROUTE0: }
# ROUTE0: ],
# ROUTE0: }
# ROUTE0: ],

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 256,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

"""One Reshard per way the units holding a value can change, on four GPUs."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm", device_count=4)
gpu = Topology("gpu", 4)
SHAPE = (4, 8)


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class SameUnits:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4, 8), "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8), "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class SplitToBroadcast:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4 @ mesh.g, 8), "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8), "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class OneToAll:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4, 8) @ mesh[0:1], "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8), "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class AllToOne:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4, 8), "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8) @ mesh[0:1], "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class ShiftedPair:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4, 8) @ mesh[0:2], "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8) @ mesh[1:3], "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class SplitToDisjointPair:
    mesh = Mesh(("gpu",), (4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4 @ mesh[0:2].g, 8), "gmem"]):
        with mesh:
            return tf.reshard(x, (4 @ mesh[2:4].g, 8), "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class StageColumns:
    """Data-parallel GPUs {0, 2} hand a stage to {1, 3}: units that are not contiguous."""
    mesh = Mesh(("gpu",), (2, 2), names=("dp", "pp"))


    @func
    def run(x: Tensor[(4, 8), "f32", (4, 8) @ mesh[:, 0], "gmem"]):
        with mesh:
            return tf.reshard(x, (4, 8) @ mesh[:, 1], "gmem")


@module(entry="run", target=target, topologies=(gpu, Topology("cta", 1)))
class ScaledHandoff:
    """GPU 0 scales by a plain parameter, so the product varies there and keeps GPU 0's mesh."""
    mesh = Mesh(("gpu",), (4,), names=("g",))


    @func
    def run(x: Tensor[SHAPE, "f32", (4, 8) @ mesh[0:1], "gmem"], s: Tensor[SHAPE, "f32", "gmem"]):
        with mesh:
            with Mesh(mesh[0:1], layout=(1,), names=("s",)) as _first:
                scaled = x * s
            moved = tf.reshard(scaled, (4, 8) @ mesh[1:2], "gmem")
            return moved
