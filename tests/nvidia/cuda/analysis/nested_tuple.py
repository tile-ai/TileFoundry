# RUN: analyze %s:NestedParam --cli-source %s:NestedParam | filecheck %s --check-prefix=CASE0

# RUN: analyze %s:NestedParam | filecheck %s --check-prefix=TUPLE0
# RUN: analyze %s:FlatParam | filecheck %s --check-prefix=TUPLE0

# RUN: analyze %s:NestedReturn | filecheck %s --check-prefix=TUPLE1
# RUN: analyze %s:FlatReturn | filecheck %s --check-prefix=TUPLE1

# RUN: analyze %s:NestedDeep | filecheck %s --check-prefix=TUPLE2
# RUN: analyze %s:FlatDeep | filecheck %s --check-prefix=TUPLE2

# TUPLE2: "functions": [
# TUPLE2: {
# TUPLE2: "function_records": {
# TUPLE2: "memory": {
# TUPLE2: "peaks": [
# TUPLE2: {
# TUPLE2: "capacity_bytes": 141000000000,
# TUPLE2-NOT: "memory_level":
# TUPLE2: "memory_level": "gmem",
# TUPLE2-NEXT: "peak_bytes": 768,
# TUPLE2: "persistent_bytes": 512{{$}}
# TUPLE2: }
# TUPLE2-NOT: "memory_level":
# TUPLE2: ],
# TUPLE2: },
# TUPLE2: },
# TUPLE2: "totals": {
# TUPLE2: "flops": {
# TUPLE2: "f32": 96{{$}}
# TUPLE2: },
# TUPLE2: "traffic": {
# TUPLE2: "gmem": {
# TUPLE2: "read": 768,
# TUPLE2: "write": 384{{$}}
# TUPLE2: }
# TUPLE2: }
# TUPLE2: }
# TUPLE2: }
# TUPLE2: ],

# TUPLE1: "functions": [
# TUPLE1: {
# TUPLE1: "function_records": {
# TUPLE1: "memory": {
# TUPLE1: "peaks": [
# TUPLE1: {
# TUPLE1: "capacity_bytes": 141000000000,
# TUPLE1-NOT: "memory_level":
# TUPLE1: "memory_level": "gmem",
# TUPLE1-NEXT: "peak_bytes": 256,
# TUPLE1: "persistent_bytes": 128{{$}}
# TUPLE1: }
# TUPLE1-NOT: "memory_level":
# TUPLE1: ],
# TUPLE1: },
# TUPLE1: },
# TUPLE1: "totals": {
# TUPLE1: "flops": {
# TUPLE1: "f32": 64{{$}}
# TUPLE1: },
# TUPLE1: "traffic": {
# TUPLE1: "gmem": {
# TUPLE1: "read": 512,
# TUPLE1: "write": 256{{$}}
# TUPLE1: }
# TUPLE1: }
# TUPLE1: }
# TUPLE1: },
# TUPLE1: ],

# TUPLE0: "functions": [
# TUPLE0: {
# TUPLE0: "function_records": {
# TUPLE0: "memory": {
# TUPLE0: "peaks": [
# TUPLE0: {
# TUPLE0: "capacity_bytes": 141000000000,
# TUPLE0-NOT: "memory_level":
# TUPLE0: "memory_level": "gmem",
# TUPLE0-NEXT: "peak_bytes": 384,
# TUPLE0: "persistent_bytes": 256{{$}}
# TUPLE0: }
# TUPLE0-NOT: "memory_level":
# TUPLE0: ],
# TUPLE0: },
# TUPLE0: },
# TUPLE0: "totals": {
# TUPLE0: "flops": {
# TUPLE0: "f32": 32{{$}}
# TUPLE0: },
# TUPLE0: "traffic": {
# TUPLE0: "gmem": {
# TUPLE0: "read": 256,
# TUPLE0: "write": 128{{$}}
# TUPLE0: }
# TUPLE0: }
# TUPLE0: }
# TUPLE0: }
# TUPLE0: ],

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 384,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

"""Tuples inside tuples, read one level at a time, beside the same programs with flat tuples.

NestedParam takes its tensors as Tuple[Tensor, Tuple[Tensor]] and picks the
inner tuple before its tensor. NestedReturn calls a function that returns
(out, (saved,)), the shape differentiate gives a forward with calls. NestedDeep
picks a tuple whose second field is a tuple again, so the picked value has more
leaves than fields. The Flat twins hold the same tensors in one level.
"""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

target = cuda.Target("nvidia.h200_sxm")


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedParam:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"]]]):
        inner = saved[1]
        return saved[0] * inner[0]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatParam:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]):
        return saved[0] * saved[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedReturn:
    @func
    def step(x: Tensor[(4, 8), "f32"]):
        out = x * x
        return out, (x,)

    @func
    def forward(x: Tensor[(4, 8), "f32"]):
        held = step(x)
        inner = held[1]
        return held[0] + inner[0]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatReturn:
    @func
    def step(x: Tensor[(4, 8), "f32"]):
        out = x * x
        return out, x

    @func
    def forward(x: Tensor[(4, 8), "f32"]):
        held = step(x)
        return held[0] + held[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class NestedDeep:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"], Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]]]):
        inner = saved[1]
        deeper = inner[1]
        return saved[0] * inner[0] + deeper[0] * deeper[1]


@module(entry="forward", target=target, topologies=(Topology("cta", 1),))
class FlatDeep:
    @func
    def forward(saved: Tuple[Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"], Tensor[(4, 8), "f32"]]):
        return saved[0] * saved[1] + saved[2] * saved[3]
