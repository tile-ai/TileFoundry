"""Pin the ANE target's construction, topology, throughput and architecture facts.

These stop the hardware documents and the ``Device`` / ``Architecture`` fields
from drifting apart.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tilefoundry import analysis, cli, target
from tilefoundry.ir import expr, types
from tilefoundry.target import hardware
from tilefoundry_apple import ane

FFN_TILE = Path(__file__).parents[1] / "fixtures" / "scheduled" / "ffn_tile.py"


def test_target_constructs_and_reads_back():
    """A Target renders as Python that evaluates back to itself; unknown ids are refused."""
    tgt = ane.Target("apple.m2_pro.ane")
    assert ane.Target() == tgt
    assert tgt.identity == "apple.m2_pro.ane"
    assert tuple(document.id for document in tgt.documents()) == ("apple.h14", "apple.m2_pro.ane")
    rendered = tgt.to_python()
    assert rendered.text == 'ane.Target("apple.m2_pro.ane")'
    namespace: dict[str, object] = {}
    for line in rendered.imports:
        exec(line, namespace)
    assert eval(rendered.text, namespace) == tgt

    with pytest.raises(hardware.UnknownDocumentError, match="apple.m2_pro.ane"):
        ane.Target("apple.m9.ane")


def test_topology_facts():
    """One engine of size 1 runs a program; its L2 is owned by the engine with 2 MiB capacity."""
    tgt = ane.Target()
    facts = tgt.get_facts(target.TopologyFacts)
    assert facts.topologies == (target.TopologyLimits("engine", 1, 1),)
    assert facts.parallel_topology == "engine"
    assert tgt.get_facts(target.TopologyLimits, "engine") == target.TopologyLimits("engine", 1, 1)
    hierarchy = tgt.get_facts(target.MemoryHierarchyFacts)
    assert {level.name: level.owner for level in hierarchy.explicit_levels} == {
        "gmem": target.SHARED_OWNER,
        "smem": "engine",
    }
    assert {level.name: level.capacity_bytes for level in hierarchy.explicit_levels} == {
        "gmem": 34359738368,
        "smem": 2 * 1024 * 1024,
    }
    assert tgt.storage_owners.order == ("engine",)
    assert tgt.device.f16_throughput == 16_710_000_000_000

    tgt.validate_program_topology(types.Topology("engine", 1))
    with pytest.raises(ValueError, match="extent 2 must satisfy 1 <= extent <= 1"):
        tgt.validate_program_topology(types.Topology("engine", 2))
    with pytest.raises(ValueError, match="unsupported topology 'thread'"):
        tgt.validate_program_topology(types.Topology("thread", 1))

    engine = tgt.get_facts(target.PerformanceServiceFacts)
    assert engine == tgt.get_facts(target.PerformanceServiceFacts, ("engine", 1, 0))
    assert engine.ops("ane_td") == 303_030
    with pytest.raises(target.UnsupportedCapabilityError, match="ane"):
        tgt.get_facts(target.PerformanceServiceFacts, "thread")


def test_roofline_of_scheduled_ffn_tile():
    """The bound divides the tile's conv flops by the fp16 peak and its gmem bytes by the bandwidth.

    x, both fp16 weights and both biases are read from gmem once and the result is written once.
    """
    tgt = ane.Target()
    device = tgt.device
    assert tgt.get_facts(target.ThroughputFacts) == target.ThroughputFacts(
        ((expr.DType.f16, device.f16_throughput),),
        device.unified_memory_bandwidth_bytes_per_second,
        "gmem",
    )
    module = cli.load_authored_ir(str(FFN_TILE))
    checked = analysis.check_program(module, module.entry_function())
    result = analysis.analyze(*checked, analysis=("roofline",))
    moved = expr.get_metadata(result.function, analysis.RegionMemoryMetadata)
    gmem = moved.traffic.storage.of("gmem").total
    assert (gmem.read, gmem.write) == (2 * (128 * 1280 + 2 * 5120 * 1280 + 5120 + 1280), 2 * 128 * 1280)
    flops = 2 * 128 * 2 * 5120 * 1280
    bound = expr.get_metadata(result.function, analysis.RooflineMetadata)
    assert bound.compute_ns == -(-flops * 1_000_000_000 // device.f16_throughput)
    assert bound.memory_ns == -(
        -gmem.total_bytes * 1_000_000_000 // device.unified_memory_bandwidth_bytes_per_second
    )
    assert bound.ideal_ns == max(bound.compute_ns, bound.memory_ns)
    assert bound.bound_by == ("compute" if bound.compute_ns > bound.memory_ns else "memory")


def test_architecture_facts():
    """The architecture lists eight instruction forms and its extent limits."""
    architecture = ane.Target().architecture
    assert len(architecture.capabilities) == len(set(architecture.capabilities)) == 8
    assert all(name.startswith(("memory.", "ne.", "pe.")) for name in architecture.capabilities)
    assert architecture.max_channels == 65536
    assert architecture.max_kernel == 32
