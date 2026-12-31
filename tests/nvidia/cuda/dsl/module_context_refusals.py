# RUN: roundtrip %s:Inheriting
# RUN: not tilefoundry analyze %s:Leveled --memory --topology block 2>&1 | filecheck %s --check-prefix=LEVEL
# RUN: not tilefoundry analyze %s:TargetMismatch --compute-cost 2>&1 | filecheck %s --check-prefix=TARGET
# RUN: not tilefoundry analyze %s:Bare --compute-cost 2>&1 | filecheck %s --check-prefix=BARE
# RUN: tilefoundry analyze %s:Inheriting --compute-cost | filecheck %s --check-prefix=INHERIT
# RUN: not tilefoundry analyze %s:TopologyFree --compute-cost 2>&1 | filecheck %s --check-prefix=FREE

# LEVEL: no topology named 'block'; effective topologies are cta, thread
# TARGET: different target
# BARE: no target is declared
# INHERIT: def run(
# FREE: different topology hierarchy ()

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132), Topology("thread", 32)))
class Leveled:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)


@module(entry="run", target=cpu.Target())
class _OnCpu:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
class TargetMismatch:
    child = _OnCpu

    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return child(x)


@module(entry="run")
class Bare:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)


@module(entry="run")
class _Undeclared:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
class Inheriting:
    child = _Undeclared

    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return child(x)


@module(entry="run", topologies=())
class _Free:
    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return tf.relu(x)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
class TopologyFree:
    child = _Free

    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return child(x)
