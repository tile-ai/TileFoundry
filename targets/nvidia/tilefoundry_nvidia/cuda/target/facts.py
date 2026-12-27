"""What a CUDA target tells the algorithms that ask it things.

Each conversion answers exactly one aggregate's question, so what a consumer can
read is visible here rather than spread through the consumers themselves. It
restates the hardware documents and instruction address requirements in the shape
the asking analysis declared.
"""

from __future__ import annotations

from tilefoundry import target
from tilefoundry.ir import expr, types
from tilefoundry_nvidia.cuda.ir.tir import memory, nn


def shared_alignment(type_: types.TensorType, plain: int) -> int:
    """The swizzle period in bytes, or the instruction's plain shared alignment."""
    layout = type_.layout
    swizzle = types.get_swizzle_portion(layout.layout if isinstance(layout, types.ShardLayout) else layout)
    width = -(-type_.dtype.bit_width // 8)
    return width << swizzle.swizzle_code.bit_length() if swizzle is not None and swizzle.bits else plain


def address_alignment(query: target.AlignmentQuery) -> target.AddressAlignmentFacts:
    """The address boundary required by one CUDA instruction's shared operand."""
    if query.type.storage is not expr.StorageKind.SMEM:
        return target.AddressAlignmentFacts(1)
    if isinstance(query.op, (memory.CopyAsyncTensor, memory.CopyAsyncTensorTx, memory.CopyReduceAsyncTensor)) and query.operand in ("src", "dst"):
        return target.AddressAlignmentFacts(shared_alignment(query.type, 128))
    if isinstance(query.op, nn.TiledMma) and isinstance(query.op.atom, nn.Wgmma) and query.operand in ("lhs", "rhs"):
        return target.AddressAlignmentFacts(shared_alignment(query.type, 16))
    if isinstance(query.op, memory.CopyAsyncBulk) and query.operand in ("src", "dst"):
        return target.AddressAlignmentFacts(16)
    return target.AddressAlignmentFacts(1)


def memory_hierarchy(tgt: "Target", query: object = None) -> target.MemoryHierarchyFacts:
    """The CUDA memory levels and how they are related.

    L1 has no capacity of its own: it and the shared-memory carveout divide one
    physical block per SM, so how much L1 a kernel gets depends on how much
    shared memory it asked for. That is stated as a capacity-sharing edge rather
    than as a number here, because only the program completes it.
    """
    architecture = tgt.architecture
    device = tgt.device
    return target.MemoryHierarchyFacts(
        explicit_levels=(
            target.ExplicitMemoryLevelFacts(
                name="gmem",
                capacity_bytes=device.hbm_capacity_bytes,
                scope="device",
                owner=device.gmem_owner,
            ),
            target.ExplicitMemoryLevelFacts(
                name="smem",
                capacity_bytes=architecture.shared_memory_per_cta_bytes,
                scope="cta",
                owner=architecture.smem_owner,
            ),
            target.ExplicitMemoryLevelFacts(
                name="rmem",
                capacity_bytes=architecture.registers_per_sm_32bit * 4,
                scope="sm",
                owner=architecture.rmem_owner,
            ),
        )
        + (
            (
                target.ExplicitMemoryLevelFacts(
                    name="tmem",
                    capacity_bytes=architecture.tensor_memory_per_cta_bytes,
                    scope="cta",
                    owner=architecture.tmem_owner,
                ),
            )
            if architecture.tensor_memory_per_cta_bytes is not None
            else ()
        ),
        implicit_levels=(
            target.ImplicitMemoryLevelFacts(name="l1", capacity_bytes=None, scope="sm"),
            target.ImplicitMemoryLevelFacts(
                name="l2", capacity_bytes=device.l2_capacity_bytes, scope="device"
            ),
        ),
        relations=(
            target.MemoryLevelRelation(kind=target.MemoryRelationKind.CACHES, near="l1", far="l2"),
            target.MemoryLevelRelation(kind=target.MemoryRelationKind.CACHES, near="l2", far="gmem"),
            target.MemoryLevelRelation(
                kind=target.MemoryRelationKind.SHARES_CAPACITY_WITH,
                near="l1",
                far="smem",
                shared_capacity_bytes=architecture.unified_l1_shared_per_sm_bytes,
            ),
        ),
    )


def card_count(tgt: "Target") -> int:
    """How many cards the deployment runs on; one when nobody said."""
    return 1 if tgt.device_count is None else tgt.device_count


def parallel_units(tgt: "Target", topology: str) -> int:
    """How many units of *topology* the deployment runs at once.

    Both the divisor a per-unit rate is the deployment peak over, and the
    answer to how many units of a topology run together -- the same number,
    asked once. A target that never said how many cards is one card.
    """
    cards = card_count(tgt)
    try:
        return {
            "gpu": cards,
            "cta": cards * tgt.device.sm_count,
            "thread": (cards * tgt.device.sm_count * tgt.architecture.max_threads_per_cta),
        }[topology]
    except KeyError:
        raise target.UnsupportedCapabilityError(
            f"cuda: no per-unit rate for topology {topology!r}; the topologies this "
            "target divides its peaks among are ('gpu', 'cta', 'thread')"
        ) from None


def asked(tgt: "Target", query: object) -> tuple[str, int, int | None]:
    """A query's topology, running units and bytes in flight; only ``cta`` counts fewer."""
    topology, active, inflight = (*query, None)[:3] if isinstance(query, tuple) else (query, None, None)
    topology = "cta" if topology is None else str(topology)
    share = parallel_units(tgt, topology)
    if active is None or topology != "cta":
        return topology, share, None
    return topology, min(active, share), inflight


def rates(
    tgt: "Target", topology: str, active: int, inflight: int | None = None
) -> target.PerformanceServiceFacts:
    """What *active* units of *topology* get through together, by kind of work.

    The one source of every CUDA rate: the roofline reads it whole and the
    timeline divides it among the *active* units. Float, service and
    shared-memory rates are the deployment's in proportion to the units that
    run. Global memory is the HBM peak, but by Little's law one CTA keeping
    *inflight* bytes in flight moves no more than *inflight* over the device's
    global-memory latency; a device stating no latency has no such cap. ``gpu``
    is every card's communication rate together, when there is more than one card.
    """
    architecture = tgt.architecture
    device = tgt.device
    cards = card_count(tgt)
    share = parallel_units(tgt, topology)
    gmem = device.hbm_bandwidth_bytes_per_second * cards
    if topology == "cta" and inflight and device.gmem_latency_ns is not None:
        gmem = min(gmem, inflight * active * 1_000_000_000 // device.gmem_latency_ns)
    bandwidth = [("gmem", gmem)]
    if (
        architecture.shared_memory_bandwidth_bytes_per_clock_per_sm is not None
        and device.sm_clock_hz is not None
    ):
        smem = (
            architecture.shared_memory_bandwidth_bytes_per_clock_per_sm
            * device.sm_clock_hz
            * device.sm_count
            * cards
            * active
            // share
        )
        bandwidth.append(("smem", smem))
    if cards > 1 and device.communication_bandwidth_bytes_per_second is not None:
        bandwidth.append(("gpu", device.communication_bandwidth_bytes_per_second * cards))
    return target.PerformanceServiceFacts(
        unit_flops=tuple(
            (dtype, peak * cards * active // share)
            for dtype, peak in sorted(
                device.dense_flops_per_second.items(), key=lambda item: item[0].name
            )
        ),
        unit_ops=tuple(
            (kind, rate * device.sm_count * cards * active // share)
            for kind, rate in sorted(device.service_ops_per_second.items())
        ),
        unit_bandwidth=tuple(bandwidth),
        topology=topology,
    )


def throughput(tgt: "Target", query: object = None) -> target.ThroughputFacts:
    """The rates a roofline divides the whole program's work by: `rates`, whole.

    Asked about no topology, the whole deployment; the bound reads global traffic.
    """
    whole = rates(tgt, *asked(tgt, query))
    communication = whole.bandwidth("gpu")
    return target.ThroughputFacts(
        peak_flops_per_second=whole.unit_flops,
        memory_bandwidth_bytes_per_second=whole.bandwidth("gmem"),
        bandwidth_level="gmem",
        communication_bandwidth_bytes_per_second=() if communication is None else (("gpu", communication),),
    )


def performance_service(tgt: "Target", query: object = None) -> target.PerformanceServiceFacts:
    """What one unit of the topology asked about gets through: `rates` among its active units."""
    topology, active, inflight = asked(tgt, query)
    whole = rates(tgt, topology, active, inflight)
    return target.PerformanceServiceFacts(
        unit_flops=tuple((dtype, rate // active) for dtype, rate in whole.unit_flops),
        unit_ops=tuple((kind, rate // active) for kind, rate in whole.unit_ops),
        unit_bandwidth=tuple((level, rate // active) for level, rate in whole.unit_bandwidth),
        topology=topology,
    )


__all__ = [
    "address_alignment",
    "memory_hierarchy",
    "parallel_units",
    "performance_service",
    "rates",
    "shared_alignment",
    "throughput",
]
