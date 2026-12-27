"""Two different child Modules that are both named Expert, under one root."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry="run")
class Expert:
    @func
    def run(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return x * 2.0


LeftExpert = Expert


@module(entry="run")
class Expert:
    @func
    def run(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return x + 1.0


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
class Root:
    left = LeftExpert
    right = Expert

    @func
    def root(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        return right(left(x))

# RUN: roundtrip %s:Expert | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="run")
# CHECK0: class Expert:
# CHECK0: @func
# CHECK0: def run(
# CHECK0: x: Tensor[(4, 8), "f32"]
# CHECK0: ) -> Tensor[(4, 8), "f32"]:
# CHECK0: v0 = 1.0
# CHECK0: v1 = tf.add(x, v0)
# CHECK0: return v1
# RUN: roundtrip %s:LeftExpert | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="run")
# CHECK1: class Expert:
# CHECK1: @func
# CHECK1: def run(
# CHECK1: x: Tensor[(4, 8), "f32"]
# CHECK1: ) -> Tensor[(4, 8), "f32"]:
# CHECK1: v0 = 2.0
# CHECK1: v1 = tf.mul(x, v0)
# CHECK1: return v1
# RUN: roundtrip %s:Root | filecheck %s --check-prefix=CHECK2
# CHECK2: @module(entry="run")
# CHECK2: class Expert:
# CHECK2: @func
# CHECK2: def run(
# CHECK2: x: Tensor[(4, 8), "f32"]
# CHECK2: ) -> Tensor[(4, 8), "f32"]:
# CHECK2: v0 = 2.0
# CHECK2: v1 = tf.mul(x, v0)
# CHECK2: return v1
# CHECK2: @module(entry="run")
# CHECK2: class Expert_2:
# CHECK2: @func
# CHECK2: def run(
# CHECK2: x: Tensor[(4, 8), "f32"]
# CHECK2: ) -> Tensor[(4, 8), "f32"]:
# CHECK2: v0 = 1.0
# CHECK2: v1 = tf.add(x, v0)
# CHECK2: return v1
# CHECK2: Expert_2.name = 'Expert'
# CHECK2: @module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
# CHECK2: class Root:
# CHECK2: left = Expert
# CHECK2: right = Expert_2
# CHECK2: @func
# CHECK2: def root(
# CHECK2: x: Tensor[(4, 8), "f32"]
# CHECK2: ) -> Tensor[(4, 8), "f32"]:
# CHECK2: v0 = left(x)
# CHECK2: v1 = right(v0)
# CHECK2: return v1
# CHECK2: del Expert, Expert_2
