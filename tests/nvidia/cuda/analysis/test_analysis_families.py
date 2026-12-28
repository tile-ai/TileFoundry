"""Pricing metadata against the target's stated rates."""

from dataclasses import replace

import pytest

from tilefoundry import analysis, target
from tilefoundry.interfaces import cost
from tilefoundry_nvidia import cuda


def test_local_duration_prices_stated_rates() -> None:
    """Compute holes fail while unstated memory levels remain unpriced.

    A compute kind promises work the machine must price, so a missing rate is an
    error. Memory traffic is timed only at levels with a stated bandwidth; the
    independently overlappable levels set a maximum rather than a sum.
    """
    tgt = cuda.Target("nvidia.h200_sxm")
    throughput = tgt.get_facts(target.ThroughputFacts)
    services = tgt.get_facts(target.PerformanceServiceFacts)
    work = analysis.ComputeCostMetadata(
        topologies=("cta",),
        flops=analysis.Breakdown(
            (("f32", analysis.Spread(total=8, per_unit=(8,), logical_groups=(((), 8),))),)
        ),
    )

    with pytest.raises(
        analysis.Error,
        match=r"^performance: selected topology 'thread', but the target's "
        r"one-unit throughputs are stated for 'cta'$",
    ):
        analysis.local_duration_ns(work, throughput, services, topology="thread")

    with pytest.raises(analysis.Error, match=r"unknown compute dtype 'f9e9m9'"):
        analysis.local_duration_ns(
            replace(
                work,
                flops=analysis.Breakdown(
                    (
                        *work.flops.kinds,
                        ("f9e9m9", analysis.Spread(total=8, per_unit=(8,), logical_groups=(((), 8),))),
                    )
                ),
            ),
            throughput,
            services,
            topology="cta",
        )

    crossed = analysis.MemoryMetadata(
        topologies=("cta",),
        traffic=analysis.Breakdown(
            (
                (
                    throughput.bandwidth_level,
                    analysis.Spread(
                        total=cost.TrafficBytes(read=4096),
                        per_unit=(cost.TrafficBytes(read=4096),),
                        logical_groups=(((), cost.TrafficBytes(read=4096)),),
                    ),
                ),
                (
                    "smem",
                    analysis.Spread(
                        total=cost.TrafficBytes(read=8192),
                        per_unit=(cost.TrafficBytes(read=8192),),
                        logical_groups=(((), cost.TrafficBytes(read=8192)),),
                    ),
                ),
            )
        ),
    )
    assert (
        analysis.local_duration_ns(
            analysis.ComputeCostMetadata(),
            throughput,
            replace(services, unit_bandwidth=()),
            moved=crossed,
            topology="cta",
        )
        == 0
    )
    priced = replace(
        services,
        unit_bandwidth=((throughput.bandwidth_level, 1024_000_000_000), ("smem", 1024_000_000_000)),
    )
    assert (
        analysis.local_duration_ns(analysis.ComputeCostMetadata(), throughput, priced, moved=crossed, topology="cta")
        == 8
    )



def test_region_lookup_selects_the_requested_memory_level():
    gmem = analysis.MemoryLevelPeak("gmem", 128, 64, 1024)
    smem = analysis.MemoryLevelPeak("smem", 32, 0, 256)
    record = analysis.RegionMemoryMetadata(solver_status="feasible", peaks=(gmem, smem))
    assert record.peak_for("gmem") == gmem
    assert record.peak_for("smem") == smem
    assert record.peak_for("rmem") is None
