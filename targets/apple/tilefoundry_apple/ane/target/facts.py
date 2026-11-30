"""What an ANE target tells the analysis families.

The memory hierarchy fixes which topology owns each storage. The throughput a
roofline divides by is the Device's measured fp16 rate and the unified memory
bandwidth at gmem; per-unit service facts stay unsupported rather than guessed.
"""

from __future__ import annotations

from tilefoundry import target
from tilefoundry.ir import expr
from tilefoundry_apple.ane import isa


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


__all__ = ["memory_hierarchy", "throughput"]
