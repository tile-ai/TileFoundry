# RUN: analyze %s:OneToAll --cli-source %s:OneToAll | filecheck %s --check-prefix=CASE0 --match-full-lines

# RUN: analyze %s:SameUnits | filecheck %s --check-prefix=ROUTE0 --match-full-lines

# RUN: analyze %s:AllToOne | filecheck %s --check-prefix=ROUTE1 --match-full-lines

# RUN: analyze %s:SplitToBroadcast | filecheck %s --check-prefix=ROUTE2 --match-full-lines

# RUN: analyze %s:OneToAll | filecheck %s --check-prefix=ROUTE3 --match-full-lines

# RUN: analyze %s:ShiftedPair | filecheck %s --check-prefix=ROUTE4 --match-full-lines

# RUN: analyze %s:SplitToDisjointPair | filecheck %s --check-prefix=ROUTE5 --match-full-lines

# RUN: analyze %s:StageColumns | filecheck %s --check-prefix=ROUTE6 --match-full-lines

# RUN: analyze %s:ScaledHandoff | filecheck %s --check-prefix=ROUTE7 --match-full-lines

# ROUTE7: functions[0].calls[1].memory.communication.gpu.logical.read = 128
# ROUTE7: functions[0].calls[1].memory.communication.gpu.per_unit[0].read = 128
# ROUTE7: functions[0].calls[1].memory.communication.gpu.total.read = 128
# ROUTE7: functions[0].calls[1].memory.traffic.gmem.logical.read = 128
# ROUTE7: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = 128
# ROUTE7: functions[0].calls[1].memory.traffic.gmem.total.read = 128
# ROUTE7: functions[0].calls[1].value = "moved:{{[0-9]+}}"

# ROUTE6: functions[0].calls[0].memory.communication.gpu.logical.read = 256
# ROUTE6: functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 128
# ROUTE6: functions[0].calls[0].memory.communication.gpu.total.read = 256
# ROUTE6: functions[0].calls[0].memory.traffic.gmem.logical.read = 128
# ROUTE6: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 128
# ROUTE6: functions[0].calls[0].memory.traffic.gmem.total.read = 256
# ROUTE6: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE5: functions[0].calls[0].memory.communication.gpu.logical.read = 128
# ROUTE5: functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 64
# ROUTE5: functions[0].calls[0].memory.communication.gpu.total.read = 128
# ROUTE5: functions[0].calls[0].memory.traffic.gmem.logical.read = 128
# ROUTE5: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 64
# ROUTE5: functions[0].calls[0].memory.traffic.gmem.total.read = 128
# ROUTE5: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE4: functions[0].calls[0].memory.communication.gpu.logical.read = 128
# ROUTE4: functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 128
# ROUTE4: functions[0].calls[0].memory.communication.gpu.total.read = 128
# ROUTE4: functions[0].calls[0].memory.traffic.gmem.logical.read = 128
# ROUTE4: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 128
# ROUTE4: functions[0].calls[0].memory.traffic.gmem.total.read = 128
# ROUTE4: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE3: functions[0].calls[0].memory.communication.gpu.logical.read = 384
# ROUTE3: functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 128
# ROUTE3: functions[0].calls[0].memory.communication.gpu.total.read = 384
# ROUTE3: functions[0].calls[0].memory.traffic.gmem.logical.read = 128
# ROUTE3: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 128
# ROUTE3: functions[0].calls[0].memory.traffic.gmem.total.read = 384
# ROUTE3: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE2: functions[0].calls[0].memory.communication.gpu.logical.read = 96
# ROUTE2: functions[0].calls[0].memory.communication.gpu.per_unit[0].read = 96
# ROUTE2: functions[0].calls[0].memory.communication.gpu.total.read = 384
# ROUTE2: functions[0].calls[0].memory.traffic.gmem.logical.read = 128
# ROUTE2: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 32
# ROUTE2: functions[0].calls[0].memory.traffic.gmem.total.read = 128
# ROUTE2: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE1: functions[0].calls[0].memory.communication = {}
# ROUTE1: functions[0].calls[0].memory.traffic = {}
# ROUTE1: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# ROUTE0: functions[0].calls[0].memory.communication = {}
# ROUTE0: functions[0].calls[0].memory.traffic = {}
# ROUTE0: functions[0].calls[0].value = "{{v[0-9]+}}:{{[0-9]+}}"

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 256
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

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
