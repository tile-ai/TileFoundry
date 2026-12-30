# RUN: roundtrip %s:CapacityExceeded.read
# RUN: tilefoundry analyze %s:CapacityExceeded.read %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:CausalStartReuse.read %t.analysis2.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:InvariantReuse.reuse %t.analysis3.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: json_facts %t.analysis3.json --key /source | filecheck %s --check-prefix=CASE2_SOURCE
# CASE2_SOURCE: for n in range(0, 6, 2):
# CASE2_SOURCE: loaded = tf.reshard({{.*}}storage="smem")
# RUN: tilefoundry analyze %s:OverlappingReads.read %t.analysis4.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis4.json | filecheck %s --check-prefix=CASE3 --match-full-lines
# RUN: tilefoundry analyze %s:PackedDtype.read %t.analysis5.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis5.json | filecheck %s --check-prefix=CASE4 --match-full-lines
# RUN: tilefoundry analyze %s:SiblingLoopReuse.read %t.analysis6.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis6.json | filecheck %s --check-prefix=CASE5 --match-full-lines
# RUN: tilefoundry analyze %s:SlicedView.read %t.analysis7.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis7.json | filecheck %s --check-prefix=CASE6 --match-full-lines
# RUN: tilefoundry analyze %s:StoreOnly.store %t.analysis8.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis8.json | filecheck %s --check-prefix=CASE7 --match-full-lines
# RUN: tilefoundry analyze %s:TruncatedWaveReuse.read %t.analysis9.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis9.json | filecheck %s --check-prefix=CASE8 --match-full-lines
# RUN: tilefoundry analyze %s:TruncatedWaveReuse.view %t.analysis10.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis10.json | filecheck %s --check-prefix=CASE9 --match-full-lines
# RUN: tilefoundry analyze %s:WaveTruncation.read %t.analysis11.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis11.json | filecheck %s --check-prefix=CASE10 --match-full-lines


# CASE0: $.functions[0].function_records.memory.advisories = []
# CASE0: $.functions[0].function_records.memory.errors length = 2
# CASE0: $.functions[0].function_records.memory.errors[0] = "rmem peak 1.50MiB exceeds capacity 256.00KiB"
# CASE0: $.functions[0].function_records.memory.errors[1] = "l2 working set 1.50MiB at the first iteration of a 1-unit wave exceeds capacity 1.00MiB"
# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1572864
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 1572864

# CASE1: $.functions[0].function_records.memory.peaks length = 2
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 16
# CASE1-NOT: $.functions[0].function_records.memory.reuse_windows{{.*}}.buffer = "x"
# CASE1: $.functions[0].function_records.memory.reuse_windows[0].buffer = "x"
# CASE1: $.functions[0].function_records.memory.reuse_windows[0].precision = "unknown"
# CASE1: $.functions[0].function_records.memory.reuse_windows[0].reuse_bytes = null
# CASE1-NOT: $.functions[0].function_records.memory.reuse_windows{{.*}}.buffer = "x"

# CASE2: $.functions[0].calls[0].performance.timeline.end_ns = 1
# CASE2: $.functions[0].calls[0].performance.timeline.start_ns = 0
# CASE2: $.functions[0].calls[0].performance.timeline.stride_ns = 0
# CASE2: $.functions[0].calls[0].performance.timeline.trips = 1
# CASE2: $.functions[0].calls[0].value = "result:{{[0-9]+}}"
# CASE2: $.functions[0].calls[2].performance.timeline.end_ns = 2
# CASE2: $.functions[0].calls[2].performance.timeline.start_ns = 1
# CASE2: $.functions[0].calls[2].performance.timeline.stride_ns = 2
# CASE2: $.functions[0].calls[2].performance.timeline.trips = 12
# CASE2: $.functions[0].calls[2].value = "loaded:{{[0-9]+}}"
# CASE2: $.functions[0].calls[3].performance.timeline.end_ns = 3
# CASE2: $.functions[0].calls[3].performance.timeline.start_ns = 2
# CASE2: $.functions[0].calls[3].performance.timeline.stride_ns = 2
# CASE2: $.functions[0].calls[3].performance.timeline.trips = 12
# CASE2: $.functions[0].calls[3].value = "result_2:{{[0-9]+}}"
# CASE2: $.functions[0].function_records["compute-cost"].flops.bf16 keys = ["logical", "per_unit", "total"]
# CASE2: $.functions[0].function_records["compute-cost"].flops.bf16.logical = 32
# CASE2: $.functions[0].function_records["compute-cost"].flops.bf16.per_unit length = 1
# CASE2: $.functions[0].function_records["compute-cost"].flops.bf16.per_unit[0] = 96
# CASE2: $.functions[0].function_records["compute-cost"].flops.bf16.total = 384
# CASE2: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 16
# CASE2: $.functions[0].function_records.memory.footprint.buffers.x.gmem.per_unit = []
# CASE2: $.functions[0].function_records.memory.footprint.buffers.x.gmem.total = 192
# CASE2: $.functions[0].function_records.memory.peaks length = 3
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64
# CASE2: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE2: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE2: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32
# CASE2: $.functions[0].function_records.memory.traffic.gmem keys = ["logical", "per_unit", "total"]
# CASE2: $.functions[0].function_records.memory.traffic.gmem.logical keys = ["read", "write"]
# CASE2: $.functions[0].function_records.memory.traffic.gmem.logical.read = 64
# CASE2: $.functions[0].function_records.memory.traffic.gmem.logical.write = 0
# CASE2: $.functions[0].function_records.memory.traffic.gmem.per_unit length = 1
# CASE2: $.functions[0].function_records.memory.traffic.gmem.per_unit[0] keys = ["read", "write"]
# CASE2: $.functions[0].function_records.memory.traffic.gmem.per_unit[0].read = 192
# CASE2: $.functions[0].function_records.memory.traffic.gmem.per_unit[0].write = 0
# CASE2: $.functions[0].function_records.memory.traffic.gmem.total keys = ["read", "write"]
# CASE2: $.functions[0].function_records.memory.traffic.gmem.total.read = 768
# CASE2: $.functions[0].function_records.memory.traffic.gmem.total.write = 0
# CASE2: $.functions[0].function_records.roofline.memory_ns = 2

# CASE3: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 24
# CASE3: $.functions[0].function_records.memory.footprint.precision = "exact"
# CASE3: $.functions[0].function_records.memory.peaks length = 2
# CASE3: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE3: $.functions[0].function_records.memory.peaks[0].peak_bytes = 32
# CASE3: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE3: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32

# CASE4: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 5
# CASE4: $.functions[0].function_records.memory.peaks length = 2
# CASE4: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE4: $.functions[0].function_records.memory.peaks[0].peak_bytes = 5
# CASE4: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE4: $.functions[0].function_records.memory.peaks[1].peak_bytes = 5

# CASE5: $.functions[0].function_records.memory.footprint.buffers keys = ["x", "y"]
# CASE5: $.functions[0].function_records.memory.peaks length = 2
# CASE5: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE5: $.functions[0].function_records.memory.peaks[0].peak_bytes = 32
# CASE5: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE5: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32
# CASE5: $.functions[0].function_records.memory.reuse_windows length = 1
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].buffer = "x"
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].fits = true
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].holds_bytes = 16
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].reuse_bytes = 32
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].space = ""
# CASE5: $.functions[0].function_records.memory.reuse_windows[0].time = "n"

# CASE6: $.functions[0].function_records.memory.footprint.buffers keys = ["x"]
# CASE6: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 32
# CASE6: $.functions[0].function_records.memory.peaks length = 3
# CASE6: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE6: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64
# CASE6: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE6: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE6: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE6: $.functions[0].function_records.memory.peaks[2].peak_bytes = 32

# CASE7: $.functions[0].function_records.memory.footprint.buffers keys = ["v1"]
# CASE7: $.functions[0].function_records.memory.footprint.buffers.v1.gmem.logical = 16
# CASE7: $.functions[0].function_records.memory.footprint.buffers.v1.gmem.total = 16
# CASE7: $.functions[0].function_records.memory.peaks length = 2
# CASE7: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE7: $.functions[0].function_records.memory.peaks[0].peak_bytes = 16
# CASE7: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE7: $.functions[0].function_records.memory.peaks[1].peak_bytes = 16
# CASE7: $.functions[0].function_records.memory.traffic.gmem.total.read = 0
# CASE7: $.functions[0].function_records.memory.traffic.gmem.total.write = 16

# CASE8: $.functions[0].function_records.memory.footprint.buffers keys = ["view::viewed:11"]
# CASE8: $.functions[0].function_records.memory.footprint.buffers["view::viewed:11"].gmem.logical = 32
# CASE8: $.functions[0].function_records.memory.footprint.buffers["view::viewed:11"].gmem.total = 64
# CASE8: $.functions[0].function_records.memory.peaks length = 2
# CASE8: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE8: $.functions[0].function_records.memory.peaks[0].peak_bytes = 96
# CASE8: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE8: $.functions[0].function_records.memory.peaks[1].peak_bytes = 32
# CASE8: $.functions[0].function_records.memory.reuse_windows length = 1
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].buffer = "view::viewed:11"
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].fits = true
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].holds_bytes = 32
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].reuse_bytes = 4192
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].space = "cta.i"
# CASE8: $.functions[0].function_records.memory.reuse_windows[0].time = ""
# CASE8: $.functions[0].function_records.memory.traffic.gmem.total.read = 8192
# CASE8: $.functions[0].function_records.memory.traffic.gmem.total.write = 0
# CASE8: $.functions[0].function_records.roofline.memory_ns = 1

# CASE9: $.functions[0].function_records.memory.peaks length = 2
# CASE9: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE9: $.functions[0].function_records.memory.peaks[0].peak_bytes = 96
# CASE9: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE9: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

# CASE10: $.functions[0].function_records.memory.footprint.buffers.x.gmem.logical = 1056
# CASE10: $.functions[0].function_records.memory.footprint.buffers.x.gmem.per_unit = []
# CASE10: $.functions[0].function_records.memory.footprint.buffers.x.gmem.total = 2112
# CASE10: $.functions[0].function_records.memory.peaks length = 2
# CASE10: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE10: $.functions[0].function_records.memory.peaks[0].peak_bytes = 2048
# CASE10: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE10: $.functions[0].function_records.memory.peaks[1].peak_bytes = 8
# CASE10: $.functions[0].function_records.memory.traffic.gmem.total.read = 2048
# CASE10: $.functions[0].function_records.memory.traffic.gmem.total.write = 0
# CASE10: $.functions[0].function_records.roofline.memory_ns = 1

"""Small placed programs whose analysis results fit in handwritten arithmetic."""

from __future__ import annotations

from dataclasses import replace

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

S, K, N = 8, 4, 6
BM, BK, BN = 4, 2, 2

_H200 = cuda.Target("nvidia.h200_sxm")
_ONE_MIB = 1024 * 1024


@module(entry="reuse", target=_H200, topologies=(Topology("cta", 4),))
class InvariantReuse:
    """Expose an ``n``-invariant read without making it dead work.

    One ``x`` tile is ``BM * BK * sizeof(bf16) = 4 * 2 * 2 = 16 B``.
    The authored nest executes it ``(S/BM) * (N/BN) * (K/BK) = 2 * 3 * 2``
    times per CTA, so its traffic is 192 B per CTA and 768 B across four CTAs.
    Its logical account omits the invariant ``n`` replication and is
    ``2 * 2 * 16 = 64 B``. Addition after each load costs 8 flops,
    giving 32 logical, 96 per CTA, and 384 total flops.
    """

    @func
    def reuse(
        x: Tensor[(S, K), "bf16"],
    ):
        with Mesh(("cta",), layout=(4,), names=("cta",)) as _cta:
            result = tf.zeros(Tensor[(BM, BK), "bf16", (BM, BK), "smem"])
            for m in tf.tile(S, BM):
                for n in tf.tile(N, BN):
                    for k in tf.tile(K, BK):
                        loaded = tf.reshard(x[m, k], (BM, BK), "smem")
                        result = loaded + loaded
            return result


@module(entry="read", target=_H200, topologies=(Topology("cta", 1),))
class OverlappingReads:
    """Two overlapping reads count their union, not their sum.

    The ranges ``[0, 8)`` and ``[4, 12)`` contain 12 distinct bf16 elements,
    so ``x`` occupies ``12 * 2 = 24 B`` rather than ``16 * 2 = 32 B``.
    """

    @func
    def read(x: Tensor[(16,), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            left = tf.reshard(x[0:8], (8,), "rmem")
            right = tf.reshard(x[4:12], (8,), "rmem")
            return left + right


@module(entry="read", target=_H200, topologies=(Topology("cta", 1),))
class SlicedView:
    """A view chain is counted in its final source coordinates and width.

    ``x[2:10]`` reaches 8 elements of the original f32 ``x``. Reshaping the
    view changes neither source nor width, so its footprint is ``8 * 4 = 32 B``.
    """

    @func
    def read(x: Tensor[(16,), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            viewed = tf.reshape(x[2:10], (2, 4))
            return tf.reshard(viewed, (2, 4), "smem")


@module(entry="store", target=_H200, topologies=(Topology("cta", 1),))
class StoreOnly:
    """A store occupies the cache even when no global boundary is read.

    The result stores 8 bf16 elements to global memory, so its write-only
    footprint is ``8 * 2 = 16 B``.
    """

    @func
    def store():
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            local = tf.zeros(Tensor[(8,), "bf16", (8,), "rmem"])
            return tf.reshard(local, (8,), "gmem")


@module(entry="read", target=_H200, topologies=(Topology("cta", 1),))
class PackedDtype:
    """Packed element bits are summed before rounding to whole bytes.

    Nine f4e2m1 elements occupy ``ceil(9 * 4 / 8) = 5 B``. Rounding each
    element separately would incorrectly report 9 B.
    """

    @func
    def read(x: Tensor[(9,), "f4e2m1"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            return tf.reshard(x, (9,), "rmem")


@module(entry="read", target=_H200, topologies=(Topology("cta", 256),))
class WaveTruncation:
    """Only the resident CTA wave contributes, and every CTA has distinct data.

    CTA ``i`` reads four bf16 values beginning at ``4 * i``. H200 runs 132 CTAs
    at once, so one wave reaches ``132 * 4 * 2 = 1056 B``; a target able to run
    all 256 declared CTAs reaches ``256 * 4 * 2 = 2048 B``.
    """

    @func
    def read(x: Tensor[(1024,), "bf16"]):
        with Mesh(("cta",), layout=(256,), names=("i",)) as cta:
            result = tf.zeros(Tensor[(4,), "bf16", (4,), "rmem"])
            for i in tf.tile(
                cta.i * (1024 // 256),
                (cta.i + 1) * (1024 // 256),
                4,
            ):
                result = tf.reshard(x[i], (4,), "rmem")
            return result


@module(
    entry="read",
    target=_H200,
    topologies=(Topology("cta", 256), Topology("thread", 2)),
)
class TruncatedWaveReuse:
    """A truncated wave keeps reuse from unrelated, unstateable work.

    The first 132 of 256 CTAs all read the same 16 bf16 values, so the window
    holds ``16 * 2 = 32 B`` and reuses ``(132 - 1) * 32 = 4192 B``. A nested
    CTA/thread loop retains coordinates from two meshes and therefore states no
    single linear order, but only slices the input and moves no gmem bytes; it
    does not participate in the L2 window and cannot suppress its row.
    """

    @func
    def view(x: Tensor[(32,), "bf16"]):
        with Mesh(("thread",), layout=(2,), names=("lane",)) as thread:
            viewed = x[16:32]
            for _lane in range(thread.lane, thread.lane + 1):
                viewed = x[0:16]
            return viewed

    @func
    def read(x: Tensor[(32,), "bf16"]):
        with Mesh(("cta",), layout=(256,), names=("i",)) as cta:
            result = tf.zeros(Tensor[(16,), "bf16", (16,), "rmem"])
            for _i in range(cta.i, cta.i + 1):
                result = tf.reshard(view(x), (16,), "rmem")
            return result


@module(entry="read", target=_H200, topologies=(Topology("cta", 1),))
class SiblingLoopReuse:
    """A time window excludes a different buffer in a sibling loop.

    Three ``n`` iterations read the same 8 bf16 values from ``x``, so its
    window holds ``8 * 2 = 16 B`` and reuses ``(3 - 1) * 16 = 32 B``. The
    sibling one-trip ``m`` loop reads all 8 values from ``y``; ``y`` belongs to
    the Function footprint but not to the ``n`` window.
    """

    @func
    def read(x: Tensor[(8,), "bf16"], y: Tensor[(8,), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            x_local = tf.zeros(Tensor[(8,), "bf16", (8,), "rmem"])
            for n in tf.tile(6, 2):
                x_local = tf.reshard(x, (8,), "rmem")
            y_local = tf.zeros(Tensor[(8,), "bf16", (8,), "rmem"])
            for m in tf.tile(1, 1):
                y_local = tf.reshard(y, (8,), "rmem")
            return x_local + y_local


_TIGHT_L2 = cuda.Target(
    replace(_H200.device, l2_capacity_bytes=_ONE_MIB),
    architecture=_H200.architecture,
)


@module(entry="read", target=_TIGHT_L2, topologies=(Topology("cta", 1),))
class CapacityExceeded:
    """A known working set produces a hand-checkable occupancy and error.

    The input holds 786432 bf16 elements, or 1572864 B = 1.50 MiB. Against a
    1048576 B = 1.00 MiB L2 that is exactly 150.0%, so it exceeds capacity.
    """

    @func
    def read(x: Tensor[(786432,), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("cta",)) as _cta:
            return tf.reshard(x, (786432,), "rmem")


@module(entry="read", target=_H200, topologies=(Topology("cta", 4),))
class CausalStartReuse:
    """Four CTAs read overlapping suffixes; their partial overlap has no exact reuse model."""

    @func
    def read(x: Tensor[(16,), "f32"]):
        with Mesh(("cta",), layout=(4,), names=("t",)) as cta:
            result = tf.zeros(Tensor[(4,), "f32", (4,), "rmem"])
            for n in range(cta.t, 4):
                result = tf.reshard(x[n * 4 : n * 4 + 4], (4,), "rmem")
            return result


__all__ = [
    "CausalStartReuse",
    "InvariantReuse",
    "CapacityExceeded",
    "SiblingLoopReuse",
    "TruncatedWaveReuse",
    "WaveTruncation",
    "OverlappingReads",
    "PackedDtype",
    "SlicedView",
    "StoreOnly",
]
