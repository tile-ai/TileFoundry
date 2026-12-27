# RUN: analyze %s:CapacityExceeded.read --cli-source %s:CapacityExceeded.read | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:CausalStartReuse.read --cli-source %s:CausalStartReuse.read | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:InvariantReuse.reuse --cli-source %s:InvariantReuse.reuse --details scopes | filecheck %s --check-prefix=CASE2
# RUN: analyze %s:OverlappingReads.read --cli-source %s:OverlappingReads.read | filecheck %s --check-prefix=CASE3
# RUN: analyze %s:PackedDtype.read --cli-source %s:PackedDtype.read | filecheck %s --check-prefix=CASE4
# RUN: analyze %s:SiblingLoopReuse.read | filecheck %s --check-prefix=CASE5
# RUN: analyze %s:SlicedView.read --cli-source %s:SlicedView.read | filecheck %s --check-prefix=CASE6
# RUN: analyze %s:StoreOnly.store --cli-source %s:StoreOnly.store | filecheck %s --check-prefix=CASE7
# RUN: analyze %s:TruncatedWaveReuse.read --cli-source %s:TruncatedWaveReuse.read | filecheck %s --check-prefix=CASE8
# RUN: analyze %s:TruncatedWaveReuse.view --cli-source %s:TruncatedWaveReuse.view | filecheck %s --check-prefix=CASE9
# RUN: analyze %s:WaveTruncation.read --cli-source %s:WaveTruncation.read | filecheck %s --check-prefix=CASE10

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1572864,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 1572864,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 64,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 16,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: "reuse_windows": [
# CASE1: {
# CASE1: "buffer": "x",
# CASE1: "precision": "unknown",
# CASE1: "reuse_bytes": null,
# CASE1: }
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "details": {
# CASE2: "InvariantReuse.reuse": {
# CASE2: "loops": {
# CASE2: "n": {
# CASE2-NEXT: "trips": 3,
# CASE2-NEXT: "variant": {
# CASE2-NEXT: "loaded": false
# CASE2: "functions": [
# CASE2: {
# CASE2: "calls": [
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 1,
# CASE2: "start_ns": 0,
# CASE2: "stride_ns": 0,
# CASE2: "trips": 1{{$}}
# CASE2: }
# CASE2: },
# CASE2: "value": "result:{{[0-9]+}}"
# CASE2: },
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 2,
# CASE2: "start_ns": 1,
# CASE2: "stride_ns": 2,
# CASE2: "trips": 12{{$}}
# CASE2: }
# CASE2: },
# CASE2: "value": "loaded:{{[0-9]+}}"
# CASE2: },
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 3,
# CASE2: "start_ns": 2,
# CASE2: "stride_ns": 2,
# CASE2: "trips": 12{{$}}
# CASE2: }
# CASE2: },
# CASE2: "value": "result_2:{{[0-9]+}}"
# CASE2: }
# CASE2: ],
# CASE2: "function_records": {
# CASE2: "compute-cost": {
# CASE2: "flops": {
# CASE2: "bf16": {
# CASE2: "logical": 32,
# CASE2: "per_unit": [
# CASE2: 96{{$}}
# CASE2: ],
# CASE2: "total": 384{{$}}
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: "memory": {
# CASE2: "footprint": {
# CASE2: "buffers": {
# CASE2: "x": {
# CASE2: "gmem": {
# CASE2: "logical": 16,
# CASE2: "per_unit": [],
# CASE2: "total": 192{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 64,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 0,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "smem",
# CASE2-NEXT: "peak_bytes": 32,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: "traffic": {
# CASE2: "gmem": {
# CASE2: "logical": {
# CASE2: "read": 64,
# CASE2: "write": 0{{$}}
# CASE2: },
# CASE2: "per_unit": [
# CASE2: {
# CASE2: "read": 192,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 768,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: },
# CASE2: }
# CASE2: },
# CASE2: "roofline": {
# CASE2: "memory_ns": 2{{$}}
# CASE2: }
# CASE2: },
# CASE2: }
# CASE2: ],

# CASE3: "allocation_over_bound": [],
# CASE3: "functions": [
# CASE3: {
# CASE3: "function_records": {
# CASE3: "memory": {
# CASE3: "footprint": {
# CASE3: "buffers": {
# CASE3: "x": {
# CASE3: "gmem": {
# CASE3: "logical": 24,
# CASE3: }
# CASE3: }
# CASE3: },
# CASE3: "precision": "exact"
# CASE3: },
# CASE3: "peaks": [
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "gmem",
# CASE3-NEXT: "peak_bytes": 32,
# CASE3: },
# CASE3: {
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "rmem",
# CASE3-NEXT: "peak_bytes": 32,
# CASE3: }
# CASE3-NOT: "memory_level":
# CASE3: ],
# CASE3: },
# CASE3: },
# CASE3: }
# CASE3: ],

# CASE4: "allocation_over_bound": [],
# CASE4: "functions": [
# CASE4: {
# CASE4: "function_records": {
# CASE4: "memory": {
# CASE4: "footprint": {
# CASE4: "buffers": {
# CASE4: "x": {
# CASE4: "gmem": {
# CASE4: "logical": 5,
# CASE4: }
# CASE4: }
# CASE4: },
# CASE4: },
# CASE4: "peaks": [
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "gmem",
# CASE4-NEXT: "peak_bytes": 5,
# CASE4: },
# CASE4: {
# CASE4-NOT: "memory_level":
# CASE4: "memory_level": "rmem",
# CASE4-NEXT: "peak_bytes": 5,
# CASE4: }
# CASE4-NOT: "memory_level":
# CASE4: ],
# CASE4: },
# CASE4: },
# CASE4: }
# CASE4: ],

# CASE5: "allocation_over_bound": [],
# CASE5: "functions": [
# CASE5: {
# CASE5: "function_records": {
# CASE5: "memory": {
# CASE5: "peaks": [
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "gmem",
# CASE5-NEXT: "peak_bytes": 32,
# CASE5: },
# CASE5: {
# CASE5-NOT: "memory_level":
# CASE5: "memory_level": "rmem",
# CASE5-NEXT: "peak_bytes": 32,
# CASE5: }
# CASE5-NOT: "memory_level":
# CASE5: ],
# CASE5: "reuse_windows": [
# CASE5: {
# CASE5: "buffer": "x",
# CASE5: "fits": true,
# CASE5: "holds_bytes": 16,
# CASE5: "reuse_bytes": 32,
# CASE5: "space": "",
# CASE5: "time": "n"
# CASE5: }
# CASE5: ],
# CASE5: },
# CASE5: },
# CASE5: }
# CASE5: ],

# CASE6: "allocation_over_bound": [],
# CASE6: "functions": [
# CASE6: {
# CASE6: "function_records": {
# CASE6: "memory": {
# CASE6: "footprint": {
# CASE6: "buffers": {
# CASE6: "x": {
# CASE6: "gmem": {
# CASE6: "logical": 32,
# CASE6: }
# CASE6: }
# CASE6: },
# CASE6: },
# CASE6: "peaks": [
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "gmem",
# CASE6-NEXT: "peak_bytes": 64,
# CASE6: },
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "rmem",
# CASE6-NEXT: "peak_bytes": 0,
# CASE6: },
# CASE6: {
# CASE6-NOT: "memory_level":
# CASE6: "memory_level": "smem",
# CASE6-NEXT: "peak_bytes": 32,
# CASE6: }
# CASE6-NOT: "memory_level":
# CASE6: ],
# CASE6: },
# CASE6: },
# CASE6: }
# CASE6: ],

# CASE7: "allocation_over_bound": [],
# CASE7: "functions": [
# CASE7: {
# CASE7: "function_records": {
# CASE7: "memory": {
# CASE7: "footprint": {
# CASE7: "buffers": {
# CASE7: "v1": {
# CASE7: "gmem": {
# CASE7: "logical": 16,
# CASE7: }
# CASE7: }
# CASE7: },
# CASE7: },
# CASE7: "peaks": [
# CASE7: {
# CASE7-NOT: "memory_level":
# CASE7: "memory_level": "gmem",
# CASE7-NEXT: "peak_bytes": 16,
# CASE7: },
# CASE7: {
# CASE7-NOT: "memory_level":
# CASE7: "memory_level": "rmem",
# CASE7-NEXT: "peak_bytes": 16,
# CASE7: }
# CASE7-NOT: "memory_level":
# CASE7: ],
# CASE7: "traffic": {
# CASE7: "gmem": {
# CASE7: "total": {
# CASE7: "read": 0,
# CASE7: "write": 16{{$}}
# CASE7: }
# CASE7: },
# CASE7: }
# CASE7: },
# CASE7: },
# CASE7: }
# CASE7: ],

# CASE8: "allocation_over_bound": [],
# CASE8: "functions": [
# CASE8: {
# CASE8: "function_records": {
# CASE8: "memory": {
# CASE8: "footprint": {
# CASE8: "buffers": {
# CASE8: "view::viewed:{{[0-9]+}}": {
# CASE8: "gmem": {
# CASE8: "logical": 32,
# CASE8: "total": 64{{$}}
# CASE8: }
# CASE8: }
# CASE8: },
# CASE8: },
# CASE8: "peaks": [
# CASE8: {
# CASE8-NOT: "memory_level":
# CASE8: "memory_level": "gmem",
# CASE8-NEXT: "peak_bytes": 96,
# CASE8: },
# CASE8: {
# CASE8-NOT: "memory_level":
# CASE8: "memory_level": "rmem",
# CASE8-NEXT: "peak_bytes": 32,
# CASE8: }
# CASE8-NOT: "memory_level":
# CASE8: ],
# CASE8: "reuse_windows": [
# CASE8: {
# CASE8: "buffer": "view::viewed:{{[0-9]+}}",
# CASE8: "fits": true,
# CASE8: "holds_bytes": 32,
# CASE8: "reuse_bytes": 4192,
# CASE8: "space": "cta.i",
# CASE8: "time": ""
# CASE8: }
# CASE8: ],
# CASE8: "traffic": {
# CASE8: "gmem": {
# CASE8: "total": {
# CASE8: "read": 8192,
# CASE8: "write": 0{{$}}
# CASE8: }
# CASE8: },
# CASE8: }
# CASE8: },
# CASE8: "roofline": {
# CASE8: "memory_ns": 1{{$}}
# CASE8: }
# CASE8: },
# CASE8: },
# CASE8: ],

# CASE9: "allocation_over_bound": [],
# CASE9: "functions": [
# CASE9: {
# CASE9: "function_records": {
# CASE9: "memory": {
# CASE9: "peaks": [
# CASE9: {
# CASE9-NOT: "memory_level":
# CASE9: "memory_level": "gmem",
# CASE9-NEXT: "peak_bytes": 96,
# CASE9: },
# CASE9: {
# CASE9-NOT: "memory_level":
# CASE9: "memory_level": "rmem",
# CASE9-NEXT: "peak_bytes": 0,
# CASE9: }
# CASE9-NOT: "memory_level":
# CASE9: ],
# CASE9: },
# CASE9: },
# CASE9: }
# CASE9: ],

# CASE10: "allocation_over_bound": [],
# CASE10: "functions": [
# CASE10: {
# CASE10: "function_records": {
# CASE10: "memory": {
# CASE10: "footprint": {
# CASE10: "buffers": {
# CASE10: "x": {
# CASE10: "gmem": {
# CASE10: "logical": 1056,
# CASE10: "per_unit": [],
# CASE10: "total": 2112{{$}}
# CASE10: }
# CASE10: }
# CASE10: },
# CASE10: },
# CASE10: "peaks": [
# CASE10: {
# CASE10-NOT: "memory_level":
# CASE10: "memory_level": "gmem",
# CASE10-NEXT: "peak_bytes": 2048,
# CASE10: },
# CASE10: {
# CASE10-NOT: "memory_level":
# CASE10: "memory_level": "rmem",
# CASE10-NEXT: "peak_bytes": 8,
# CASE10: }
# CASE10-NOT: "memory_level":
# CASE10: ],
# CASE10: "traffic": {
# CASE10: "gmem": {
# CASE10: "total": {
# CASE10: "read": 2048,
# CASE10: "write": 0{{$}}
# CASE10: }
# CASE10: },
# CASE10: }
# CASE10: },
# CASE10: "roofline": {
# CASE10: "memory_ns": 1{{$}}
# CASE10: }
# CASE10: },
# CASE10: }
# CASE10: ],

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
