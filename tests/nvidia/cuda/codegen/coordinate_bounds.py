# RUN: roundtrip %s:CoordinateBounds
# RUN: build %s
# RUN: emit %s | filecheck %s --check-prefix=BOUNDS

# BOUNDS-NOT: for (
# BOUNDS-NOT: (0)
# BOUNDS: for ({{.*}} = unit_{{[0-9]+}}; {{.*}} < 40;
# BOUNDS-NOT: for (
# BOUNDS-NOT: (0)
# BOUNDS: for ({{.*}} = k_{{[0-9]+}}; {{.*}} < 80;
# BOUNDS-NOT: for (
# BOUNDS-NOT: (0)

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
class CoordinateBounds:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
    def device():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
            unit = thread.lane
            for i in range(unit, 40):
                pass
            k = unit * 2
            for j in range(k, 80):
                pass

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(device, grid=(1, 1, 1), block=(32, 1, 1))
