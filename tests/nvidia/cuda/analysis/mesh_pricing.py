# RUN: analyze %s:PlacedWindow.f --cli-source %s:PlacedWindow.f | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:SharedWindow.f --cli-source %s:SharedWindow.f | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:UnderFilled.f --cli-source %s:UnderFilled.f | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "memory": {
# CASE0: "traffic": {
# CASE0: "gmem": {
# CASE0: "logical": {
# CASE0: "read": 0,
# CASE0: "write": 1024{{$}}
# CASE0: },
# CASE0: "per_unit": [
# CASE0: {
# CASE0: "read": 0,
# CASE0: "write": 1024{{$}}
# CASE0: }
# CASE0: ],
# CASE0: "total": {
# CASE0: "read": 0,
# CASE0: "write": 4096{{$}}
# CASE0: }
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "value": "out:{{[0-9]+}}"
# CASE0: },
# CASE0: {
# CASE0: "memory": {
# CASE0: "traffic": {
# CASE0: "gmem": {
# CASE0: "logical": {
# CASE0: "read": 256,
# CASE0: "write": 256{{$}}
# CASE0: },
# CASE0: "per_unit": [
# CASE0: {
# CASE0: "read": 256,
# CASE0: "write": 256{{$}}
# CASE0: }
# CASE0: ],
# CASE0: "total": {
# CASE0: "read": 1024,
# CASE0: "write": 1024{{$}}
# CASE0: }
# CASE0: },
# CASE0: }
# CASE0: },
# CASE0: "performance": {
# CASE0: "timeline": {
# CASE0: "end_ns": 7,
# CASE0: "start_ns": 0,
# CASE0: "stride_ns": 0,
# CASE0: "trips": 1{{$}}
# CASE0: }
# CASE0: },
# CASE0: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# CASE0: }
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1280,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 0,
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
# CASE1: "calls": [
# CASE1: {
# CASE1: "memory": {
# CASE1: "traffic": {
# CASE1: "gmem": {
# CASE1: "logical": {
# CASE1: "read": 0,
# CASE1: "write": 1024{{$}}
# CASE1: },
# CASE1: "per_unit": [
# CASE1: {
# CASE1: "read": 0,
# CASE1: "write": 1024{{$}}
# CASE1: }
# CASE1: ],
# CASE1: "total": {
# CASE1: "read": 0,
# CASE1: "write": 4096{{$}}
# CASE1: }
# CASE1: }
# CASE1: }
# CASE1: },
# CASE1: "value": "out:{{[0-9]+}}"
# CASE1: },
# CASE1: {
# CASE1: "memory": {
# CASE1: "traffic": {
# CASE1: "gmem": {
# CASE1: "logical": {
# CASE1: "read": 256,
# CASE1: "write": 256{{$}}
# CASE1: },
# CASE1: "per_unit": [
# CASE1: {
# CASE1: "read": 256,
# CASE1: "write": 256{{$}}
# CASE1: }
# CASE1: ],
# CASE1: "total": {
# CASE1: "read": 1024,
# CASE1: "write": 1024{{$}}
# CASE1: }
# CASE1: },
# CASE1: }
# CASE1: },
# CASE1: "performance": {
# CASE1: "timeline": {
# CASE1: "end_ns": 3,
# CASE1: "start_ns": 0,
# CASE1: "stride_ns": 3,
# CASE1: "trips": 4{{$}}
# CASE1: }
# CASE1: },
# CASE1: "value": "out_2:{{[0-9]+}}"
# CASE1: }
# CASE1: ],
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 1280,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 0,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

# CASE2: "allocation_over_bound": [],
# CASE2: "functions": [
# CASE2: {
# CASE2: "calls": [
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 354,
# CASE2: "start_ns": 0,
# CASE2: "stride_ns": 0,
# CASE2: "trips": 1{{$}}
# CASE2: }
# CASE2: },
# CASE2: "value": "held:{{[0-9]+}}"
# CASE2: },
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 708,
# CASE2: "start_ns": 354,
# CASE2: "stride_ns": 0,
# CASE2: "trips": 1{{$}}
# CASE2: }
# CASE2: },
# CASE2: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# CASE2: }
# CASE2: ],
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 1310720,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 16384,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: "performance": {
# CASE2: "wave": [
# CASE2: 40,
# CASE2: 132{{$}}
# CASE2: ]
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

"""Programs priced by the mesh that runs them.

``UnderFilled`` runs 40 of the 132 declared lanes. ``SharedWindow`` has every
position write the same window; ``PlacedWindow`` gives each position a window
of its own.
"""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_H200 = cuda.Target("nvidia.h200_sxm")
ROW = 8192


@module(entry="f", target=_H200, topologies=(Topology("cta", 132),))
class UnderFilled:
    """Forty of the 132 declared lanes run the whole program."""

    @func
    def f(x: Tensor[(40, ROW), "bf16"]):
        with Mesh(("cta",), layout=(40,), names=("lane",)) as cta:
            held = tf.reshard(x, (40 @ cta.lane, ROW), "rmem")
            return tf.reshard(held, (40, ROW), "gmem")


@module(entry="f", target=_H200, topologies=(Topology("cta", 4),))
class SharedWindow:
    """A zeros and a loop-placed insert_slice every position performs alike."""

    @func
    def f(y: Tensor[(1, 8, 16), "bf16"]) -> Tensor[(4, 8, 16), "bf16"]:
        with Mesh(("cta",), layout=(4,), names=("tile",)) as _cta:
            out = tf.zeros(Tensor[(4, 8, 16), "bf16"])
            for t in tf.tile(4, 1):
                out = tf.insert_slice(out, y, (t, 0, 0))
            return out


@module(entry="f", target=_H200, topologies=(Topology("cta", 4),))
class PlacedWindow:
    """Offsets naming the mesh coordinate give each position a window of its own."""

    @func
    def f(y: Tensor[(1, 8, 16), "bf16"]) -> Tensor[(4, 8, 16), "bf16"]:
        with Mesh(("cta",), layout=(4,), names=("tile",)) as cta:
            out = tf.zeros(Tensor[(4, 8, 16), "bf16"])
            return tf.insert_slice(out, y, (cta.tile, 0, 0))
