from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(topologies=[Topology("cta", 132)], target=cuda.Target("nvidia.h200_sxm"))
class Invalid:
    pass

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: TypeError: @module: topologies must be a tuple of Topology, got [Topology(name='cta', size=132)]
