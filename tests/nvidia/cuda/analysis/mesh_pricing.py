# RUN: analyze %s:PlacedWindow.f --cli-source %s:PlacedWindow.f | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:SharedWindow.f --cli-source %s:SharedWindow.f | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:UnderFilled.f --cli-source %s:UnderFilled.f | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: functions[0].calls[0].memory.traffic.gmem.logical.read = 0
# CASE0: functions[0].calls[0].memory.traffic.gmem.logical.write = 1024
# CASE0: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 0
# CASE0: functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 1024
# CASE0: functions[0].calls[0].memory.traffic.gmem.total.read = 0
# CASE0: functions[0].calls[0].memory.traffic.gmem.total.write = 4096
# CASE0: functions[0].calls[0].value = "out:{{[0-9]+}}"
# CASE0: functions[0].calls[2].memory.traffic.gmem.logical.read = 256
# CASE0: functions[0].calls[2].memory.traffic.gmem.logical.write = 256
# CASE0: functions[0].calls[2].memory.traffic.gmem.per_unit[0].read = 256
# CASE0: functions[0].calls[2].memory.traffic.gmem.per_unit[0].write = 256
# CASE0: functions[0].calls[2].memory.traffic.gmem.total.read = 1024
# CASE0: functions[0].calls[2].memory.traffic.gmem.total.write = 1024
# CASE0: functions[0].calls[2].performance.timeline.end_ns = 7
# CASE0: functions[0].calls[2].performance.timeline.start_ns = 0
# CASE0: functions[0].calls[2].performance.timeline.stride_ns = 0
# CASE0: functions[0].calls[2].performance.timeline.trips = 1
# CASE0: functions[0].calls[2].value = "{{v[0-9]+}}:{{[0-9]+}}"
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1280
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: functions[0].calls[0].memory.traffic.gmem.logical.read = 0
# CASE1: functions[0].calls[0].memory.traffic.gmem.logical.write = 1024
# CASE1: functions[0].calls[0].memory.traffic.gmem.per_unit[0].read = 0
# CASE1: functions[0].calls[0].memory.traffic.gmem.per_unit[0].write = 1024
# CASE1: functions[0].calls[0].memory.traffic.gmem.total.read = 0
# CASE1: functions[0].calls[0].memory.traffic.gmem.total.write = 4096
# CASE1: functions[0].calls[0].value = "out:{{[0-9]+}}"
# CASE1: functions[0].calls[1].memory.traffic.gmem.logical.read = 256
# CASE1: functions[0].calls[1].memory.traffic.gmem.logical.write = 256
# CASE1: functions[0].calls[1].memory.traffic.gmem.per_unit[0].read = 256
# CASE1: functions[0].calls[1].memory.traffic.gmem.per_unit[0].write = 256
# CASE1: functions[0].calls[1].memory.traffic.gmem.total.read = 1024
# CASE1: functions[0].calls[1].memory.traffic.gmem.total.write = 1024
# CASE1: functions[0].calls[1].performance.timeline.end_ns = 3
# CASE1: functions[0].calls[1].performance.timeline.start_ns = 0
# CASE1: functions[0].calls[1].performance.timeline.stride_ns = 3
# CASE1: functions[0].calls[1].performance.timeline.trips = 4
# CASE1: functions[0].calls[1].value = "out_2:{{[0-9]+}}"
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1280
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: functions[0].calls[0].performance.timeline.end_ns = 354
# CASE2: functions[0].calls[0].performance.timeline.start_ns = 0
# CASE2: functions[0].calls[0].performance.timeline.stride_ns = 0
# CASE2: functions[0].calls[0].performance.timeline.trips = 1
# CASE2: functions[0].calls[0].value = "held:{{[0-9]+}}"
# CASE2: functions[0].calls[1].performance.timeline.end_ns = 708
# CASE2: functions[0].calls[1].performance.timeline.start_ns = 354
# CASE2: functions[0].calls[1].performance.timeline.stride_ns = 0
# CASE2: functions[0].calls[1].performance.timeline.trips = 1
# CASE2: functions[0].calls[1].value = "{{v[0-9]+}}:{{[0-9]+}}"
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1310720
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 16384
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.performance.wave[0] = 40
# CASE2: functions[0].function_records.performance.wave[1] = 132

"""Programs priced by the mesh that runs them.

``UnderFilled`` runs 40 of the 132 declared lanes. ``SharedWindow`` has every
position write the same window; ``PlacedWindow`` gives each position a window
of its own.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
ROW = 8192


@module(entry="f", target=_H200, topologies=(Topology("cta", 132),))
class UnderFilled:
    """Forty of the 132 declared lanes run the whole program."""

    @func
    def f(x: Tensor[(40, ROW), "bf16"]):
        with Mesh(("cta",), layout=(40,), names=("lane",)) as cta:
            held = tf.reshard(x, (40 @ cta.lane, ROW), "rmem")
            return tf.reshard(held, (40, ROW), "gmem")


@module(entry="f", target=_H200, topologies=(Topology("cta", 4),))
class SharedWindow:
    """A zeros and a loop-placed insert_slice every position performs alike."""

    @func
    def f(y: Tensor[(1, 8, 16), "bf16"]) -> Tensor[(4, 8, 16), "bf16"]:
        with Mesh(("cta",), layout=(4,), names=("tile",)) as _cta:
            out = tf.zeros(Tensor[(4, 8, 16), "bf16"])
            for t in tf.tile(4, 1):
                out = tf.insert_slice(out, y, (t, 0, 0))
            return out


@module(entry="f", target=_H200, topologies=(Topology("cta", 4),))
class PlacedWindow:
    """Offsets naming the mesh coordinate give each position a window of its own."""

    @func
    def f(y: Tensor[(1, 8, 16), "bf16"]) -> Tensor[(4, 8, 16), "bf16"]:
        with Mesh(("cta",), layout=(4,), names=("tile",)) as cta:
            out = tf.zeros(Tensor[(4, 8, 16), "bf16"])
            return tf.insert_slice(out, y, (cta.tile, 0, 0))
