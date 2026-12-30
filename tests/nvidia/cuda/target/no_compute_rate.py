# RUN: roundtrip %s:NoComputeRate
# RUN: not tilefoundry analyze %s:NoComputeRate --performance 2>&1 | filecheck %s
# CHECK: {{^}}tilefoundry: error: performance: target states no one-unit throughput for dtype 'f32' at 'cta'{{$}}

from dataclasses import replace

from tilefoundry import target
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


class NoComputeUnitRate(cuda.Target):
    name = "tests.nvidia.cuda.target.no_compute_unit_rate"

    def get_facts(self, facts_type, query=None):
        facts = super().get_facts(facts_type, query)
        if facts_type is target.PerformanceServiceFacts:
            return replace(facts, unit_flops=())
        return facts


@module(entry="run", target=NoComputeUnitRate("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
class NoComputeRate:
    @func
    def run(a: Tensor[(16,), "f32"], b: Tensor[(16,), "f32"]):
        return a + b
