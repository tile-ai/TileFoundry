"""Pin the Metal target's construction, topology and architecture facts.

These stop the hardware documents and the ``Device`` / ``Architecture`` fields
from drifting apart, and keep every recorded source readable upstream.
"""

from __future__ import annotations

from tilefoundry import target
from tilefoundry_apple import metal


def test_topology_facts():
    """Threadgroups are unbounded, one holds at most 1024 threads, and each memory has its owner."""
    tgt = metal.Target()
    facts = tgt.get_facts(target.TopologyFacts)
    assert facts.topologies == (
        target.TopologyLimits("threadgroup", None, None),
        target.TopologyLimits("thread", 1024, None),
    )
    assert facts.parallel_topology == "threadgroup"
    assert tgt.get_facts(target.TopologyLimits, "thread") == target.TopologyLimits("thread", 1024, None)
    hierarchy = tgt.get_facts(target.MemoryHierarchyFacts)
    assert {level.name: level.owner for level in hierarchy.explicit_levels} == {
        "gmem": "target",
        "smem": "threadgroup",
        "rmem": "thread",
    }
    assert tgt.storage_owners.order == ("threadgroup", "thread")


def test_architecture_facts():
    """The architecture lists 27 MSL native functions at SIMD width 32, from public sources."""
    architecture = metal.Target().architecture
    assert architecture.simd_width == 32
    assert len(architecture.capabilities) == len(set(architecture.capabilities)) == 27
    assert all(name.startswith(("simd_", "simdgroup_")) for name in architecture.capabilities)

    for document in metal.Target.hardware.documents().values():
        for fact in document.facts.values():
            for private in ("/Users", "ANE-Research", "artifacts/"):
                assert private not in (fact.source or "")
