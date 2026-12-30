# RUN: roundtrip %s:ExtraTopology
# RUN: not as_script %s:UnsupportedTopology 2>&1 | filecheck %s
# CHECK: {{^}}VerifyError: MeshScope: in 'scoped': topology 'warp'{{.*}}supports {gpu, cta, thread, custom, unknown}{{$}}

from tilefoundry import target
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


class ExtraTopologyCudaTarget(cuda.Target):
    name = "tests.core.target.extra_topology_cuda"
    extra_levels = (
        target.TopologyLimits("custom", 1, None),
        target.TopologyLimits("unknown", 1, None),
    )

    def get_facts(self, facts_type: type, query: object | None = None):
        if facts_type is target.TopologyFacts and query is None:
            inherited = super().get_facts(facts_type, query)
            return target.TopologyFacts(
                (*inherited.topologies, *self.extra_levels),
                parallel_topology=inherited.parallel_topology,
            )
        if facts_type is target.TopologyLimits:
            for level in self.extra_levels:
                if level.name == query:
                    return level
        return super().get_facts(facts_type, query)


CUSTOM = ExtraTopologyCudaTarget("nvidia.h200_sxm")


@module(entry="scoped", target=cpu.Target())
class ExtraTopology:
    @prim_func(target=CUSTOM)
    def scoped():
        with Mesh((Topology("custom", 1),), layout=(1,)):
            pass


@module(entry="scoped", target=cpu.Target())
class UnsupportedTopology:
    @prim_func(target=CUSTOM)
    def scoped():
        with Mesh((Topology("warp", 1),), layout=(1,)):
            pass
