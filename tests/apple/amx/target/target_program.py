# RUN: tilefoundry target list | filecheck %s --check-prefix=LIST
# RUN: tilefoundry target show apple.m2_pro | filecheck %s --check-prefix=SHOW
# RUN: as_script %s:Default | filecheck %s --check-prefix=PRINTED
# RUN: roundtrip %s:Default
# RUN: tilefoundry analyze %s:Default | filecheck %s --check-prefix=ANALYZE
# RUN: tilefoundry analyze %s:Symbolic --dim workers=12 | filecheck %s --check-prefix=ANALYZE
# RUN: not tilefoundry analyze %s:TooWide 2>&1 | filecheck %s --check-prefix=WIDE
# RUN: not tilefoundry analyze %s:Zero 2>&1 | filecheck %s --check-prefix=ZERO
# RUN: not tilefoundry analyze %s:Cta 2>&1 | filecheck %s --check-prefix=CTA
# RUN: not tilefoundry analyze %s:Engine 2>&1 | filecheck %s --check-prefix=ENGINE

# LIST-DAG: amx.Target("apple.m2_pro"){{ +}}identity: apple.m2_pro
# LIST-DAG: cpu.Target(){{ +}}identity: cpu
# SHOW: architecture: apple.amx
# SHOW: device: apple.m2_pro
# PRINTED: target=amx.Target("apple.m2_pro")
# ANALYZE: v0 = tf.add(x, x)
# WIDE: topology 'thread' extent 13 must satisfy 1 <= extent <= 12
# ZERO: must be positive
# CTA: unsupported topology 'cta'{{.*}}('thread',)
# ENGINE: unsupported topology 'amx'

from tilefoundry.dsl import *
from tilefoundry_apple import amx


@module(entry="run", target=amx.Target(), topologies=(Topology("thread", 12),))
class Default:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x


@module(entry="run", target=amx.Target(), topologies=(Topology("thread", DimVar("workers", 1, 12)),))
class Symbolic:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x


@module(entry="run", target=amx.Target(), topologies=(Topology("thread", 13),))
class TooWide:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x


@module(entry="run", target=amx.Target(), topologies=(Topology("thread", 0),))
class Zero:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x


@module(entry="run", target=amx.Target(), topologies=(Topology("cta", 4),))
class Cta:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x


@module(entry="run", target=amx.Target(), topologies=(Topology("amx", 1),))
class Engine:
    @func
    def run(x: Tensor[(16,), "f32"]):
        return x + x
