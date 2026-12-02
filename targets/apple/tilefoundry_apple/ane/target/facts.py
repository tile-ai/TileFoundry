"""What an ANE target tells the analysis families.

The memory hierarchy fixes which topology owns each storage. The throughput a
roofline divides by is the Device's measured fp16 rate and the unified memory
bandwidth at gmem. The engine's service facts also price the calibrated TD overhead.
"""

from __future__ import annotations

from dataclasses import dataclass

from tilefoundry import target
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa
from tilefoundry_apple.ane.isa import window_rules
from tilefoundry_apple.ane.isa.row_rules import WholeRowAttentionFacts


def memory_hierarchy(tgt: target.Target, query: object = None) -> target.MemoryHierarchyFacts:
    """Unified memory shared by the target, and the on-chip L2 buffer of the engine."""
    device = tgt.device
    return target.MemoryHierarchyFacts(
        explicit_levels=(
            target.ExplicitMemoryLevelFacts(
                name="gmem",
                capacity_bytes=device.unified_memory_capacity_bytes,
                scope="device",
                owner=target.SHARED_OWNER,
            ),
            target.ExplicitMemoryLevelFacts(
                name="smem",
                capacity_bytes=isa.dma.L2_CAPACITY,
                scope="engine",
                owner="engine",
            ),
        ),
        implicit_levels=(),
        relations=(),
    )


def throughput(tgt: target.Target, query: object = None) -> target.ThroughputFacts:
    """The whole-engine fp16 rate and the bandwidth of the unified memory every DMA crosses."""
    device = tgt.device
    return target.ThroughputFacts(
        peak_flops_per_second=((expr.DType.f16, device.f16_throughput),),
        memory_bandwidth_bytes_per_second=device.unified_memory_bandwidth_bytes_per_second,
        bandwidth_level="gmem",
    )


def performance_service(tgt: target.Target) -> target.PerformanceServiceFacts:
    """One engine issues a task descriptor about every 3.3 microseconds."""
    rates = throughput(tgt)
    return target.PerformanceServiceFacts(
        unit_flops=rates.peak_flops_per_second,
        unit_ops=(("ane_td", 303_030),),
        unit_bandwidth=(("gmem", rates.memory_bandwidth_bytes_per_second),),
        topology="engine",
    )


@dataclass(frozen=True)
class PackedSpatialFacts:
    """Supported link schedules for separately lowered spatial position windows."""

    profiles: tuple[window_rules.PackedSpatial, ...] = window_rules.PACKED_SPATIAL


__all__ = ["PackedSpatialFacts", "WholeRowAttentionFacts", "memory_hierarchy", "performance_service", "throughput"]
