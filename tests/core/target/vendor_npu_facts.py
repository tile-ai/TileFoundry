# RUN: roundtrip %s:Npu
# RUN: tilefoundry analyze %s:Npu %t.json --memory --roofline --json
# RUN: json_facts %t.json | filecheck %s --check-prefix=FACTS
# RUN: tilefoundry analyze %s:NpuMatmul %t.matmul.json --roofline --json
# RUN: json_facts %t.matmul.json | filecheck %s --check-prefix=MATMUL --match-full-lines
# RUN: not tilefoundry analyze %s:TooWide --memory 2>&1 | filecheck %s --check-prefix=WIDE
# RUN: not tilefoundry analyze %s:Broken --roofline 2>&1 | filecheck %s --check-prefix=BROKEN
# RUN: not build %s:NpuKernel 2>&1 | filecheck %s --check-prefix=NOCODEGEN

# FACTS-DAG: $.target = "vendor.npu"
# FACTS-DAG: $.functions[0].function_records.memory.peaks[0].capacity_bytes = 64000000000
# FACTS-DAG: $.functions[0].function_records.roofline.memory_ns = 99
# MATMUL: $.functions[0].function_records.roofline.compute_ns = 1074
# WIDE: 1 <= extent <= 256
# BROKEN-NOT: Traceback
# BROKEN: {{^}}tilefoundry: error: BrokenFactsTarget: Facts projection for ThroughputFacts returned object
# BROKEN-NOT: Traceback
# NOCODEGEN: VendorNpuTarget (vendor.npu): no code generator

from tests.core.target.Inputs.vendor_npu import VendorNpuTarget
from tilefoundry import target
from tilefoundry.dsl import *


class BrokenFactsTarget(target.Target):
    name = "tests.core.target.broken_facts"

    def get_facts(self, facts_type, query=None):
        if facts_type is target.ThroughputFacts:
            return target.facts_result(self, facts_type, object())
        return VendorNpuTarget().get_facts(facts_type, query)


@module(entry="run", target=VendorNpuTarget(), topologies=(Topology("core", 256),))
class Npu:
    @func
    def run(a: Tensor[(256, 64), "f32"], b: Tensor[(256, 64), "f32"]):
        return a + b


@module(entry="run", target=VendorNpuTarget(), topologies=(Topology("core", 257),))
class TooWide:
    @func
    def run(a: Tensor[(16,), "f32"]):
        return a + a


@module(entry="run", target=BrokenFactsTarget(), topologies=(Topology("core", 1),))
class Broken:
    @func
    def run(a: Tensor[(16,), "f32"]):
        return a + a


NPU = VendorNpuTarget()


@module(entry="run", target=NPU, topologies=(Topology("core", 1),))
class NpuKernel:
    @prim_func(target=NPU)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="run", target=VendorNpuTarget(), topologies=(Topology("core", 256),))
class NpuMatmul:
    @func
    def run(a: Tensor[(1024, 1024), "f32"], b: Tensor[(1024, 1024), "f32"]):
        return tf.matmul(a, b)
