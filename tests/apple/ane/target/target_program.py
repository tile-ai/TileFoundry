# RUN: tilefoundry target show apple.m2_pro.ane | filecheck %s --check-prefix=SHOW
# RUN: tilefoundry target list | filecheck %s --check-prefix=LIST
# RUN: roundtrip %s:Default | filecheck %s --check-prefix=PRINTED
# RUN: roundtrip %s:Default
# RUN: not as_script %s:Unknown 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not tilefoundry analyze %s:TwoEngines --memory 2>&1 | filecheck %s --check-prefix=TWO
# RUN: not tilefoundry analyze %s:Threads --memory 2>&1 | filecheck %s --check-prefix=THREAD
# RUN: tilefoundry analyze %s:Default %t.json --memory --json
# RUN: json_facts %t.json | filecheck %s --check-prefix=MEMORY

# SHOW: architecture: apple.h14
# SHOW: device: apple.m2_pro.ane
# SHOW: capabilities: ['memory.load', 'memory.store', 'ne.conv', 'ne.bypass', 'pe.pool', 'pe.unary', 'pe.binary', 'pe.reduce']
# SHOW: conv.max_kernel: 32 count
# SHOW: tensor.max_channels: 65536 count
# SHOW: memory.unified.capacity: 34359738368 byte
# SHOW: throughput.f16: 16710000000000 flop/s
# LIST: ane.Target("apple.m2_pro.ane"){{ +}}identity: apple.m2_pro.ane
# PRINTED: @module({{.*}}target=ane.Target("apple.m2_pro.ane")
# UNKNOWN: apple.m9.ane
# TWO: topology 'engine' extent 2 must satisfy 1 <= extent <= 1
# THREAD: unsupported topology 'thread'
# MEMORY-DAG: $.target = "apple.m2_pro.ane"
# MEMORY-DAG: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# MEMORY-DAG: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 34359738368

from tilefoundry.dsl import *
from tilefoundry_apple import ane


@module(entry="run", target=ane.Target(), topologies=(Topology("engine", 1),))
class Default:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        return x + x


@module(entry="run", target=ane.Target("apple.m9.ane"), topologies=(Topology("engine", 1),))
class Unknown:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        return x + x


@module(entry="run", target=ane.Target(), topologies=(Topology("engine", 2),))
class TwoEngines:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        return x + x


@module(entry="run", target=ane.Target(), topologies=(Topology("thread", 1),))
class Threads:
    @func
    def run(x: Tensor[(1, 32, 16, 16), "f16"]):
        return x + x
