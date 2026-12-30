# RUN: roundtrip %s:Coordinate
# RUN: build %s
# RUN: emit %s | filecheck %s --check-prefix=SCALAR

# SCALAR: auto [[UNIT:unit_[0-9]+]] = cute::get<0>(cute::flatten(tilefoundry::mesh_coords(
# SCALAR: auto selected_{{[0-9]+}} = choices_{{[0-9]+}}[[[UNIT]]];
# SCALAR: auto k2_{{[0-9]+}} = (1 - k_{{[0-9]+}});

"""Mesh coordinates and dimension arithmetic bind scalars used by tuple selection."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
class Coordinate:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
    def device():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
            unit = thread.lane
            choices = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
            selected = choices[unit]
            for k in range(2):
                k2 = 1 - k

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(device, grid=(1, 1, 1), block=(32, 1, 1))
