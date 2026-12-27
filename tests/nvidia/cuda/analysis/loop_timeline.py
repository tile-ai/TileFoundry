# RUN: analyze %s:LoopTimeline.contiguous --cli-source %s:LoopTimeline.contiguous | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:LoopTimeline.separated --cli-source %s:LoopTimeline.separated | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:LoopTimeline.single --cli-source %s:LoopTimeline.single | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "performance": {
# CASE0: "timeline": {
# CASE0: "end_ns": 23,
# CASE0: "start_ns": 0,
# CASE0: "stride_ns": 23,
# CASE0: "trips": 6{{$}}
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: {
# CASE0: "performance": {
# CASE0: "timeline": {
# CASE0: "end_ns": 161,
# CASE0: "start_ns": 138,
# CASE0: "stride_ns": 0,
# CASE0: "trips": 1{{$}}
# CASE0: }
# CASE0: },
# CASE0: }
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1024,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: "performance": {
# CASE0: "timeline": {
# CASE0: "end_ns": 161,
# CASE0: "start_ns": 0,
# CASE0: "stride_ns": 0,
# CASE0: "trips": 1{{$}}
# CASE0: },
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "calls": [
# CASE1: {
# CASE1: "performance": {
# CASE1: "timeline": {
# CASE1: "end_ns": 23,
# CASE1: "start_ns": 0,
# CASE1: "stride_ns": 23,
# CASE1: "trips": 3{{$}}
# CASE1: }
# CASE1: },
# CASE1: },
# CASE1: {
# CASE1: "performance": {
# CASE1: "timeline": {
# CASE1: "end_ns": 92,
# CASE1: "start_ns": 69,
# CASE1: "stride_ns": 92,
# CASE1: "trips": 2{{$}}
# CASE1: }
# CASE1: },
# CASE1: },
# CASE1: {
# CASE1: "performance": {
# CASE1: "timeline": {
# CASE1: "end_ns": 207,
# CASE1: "start_ns": 184,
# CASE1: "stride_ns": 0,
# CASE1: "trips": 1{{$}}
# CASE1: }
# CASE1: },
# CASE1: }
# CASE1: ],
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 1536,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: "performance": {
# CASE1: "timeline": {
# CASE1: "end_ns": 207,
# CASE1: "start_ns": 0,
# CASE1: "stride_ns": 0,
# CASE1: "trips": 1{{$}}
# CASE1: },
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
# CASE2: "end_ns": 23,
# CASE2: "start_ns": 0,
# CASE2: "stride_ns": 23,
# CASE2: "trips": 3{{$}}
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: {
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 92,
# CASE2: "start_ns": 69,
# CASE2: "stride_ns": 0,
# CASE2: "trips": 1{{$}}
# CASE2: }
# CASE2: },
# CASE2: }
# CASE2: ],
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 1024,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: "performance": {
# CASE2: "timeline": {
# CASE2: "end_ns": 92,
# CASE2: "start_ns": 0,
# CASE2: "stride_ns": 0,
# CASE2: "trips": 1{{$}}
# CASE2: },
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

"""Serial loops followed by a consumer of their result."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="single",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 1),),
)
class LoopTimeline:
    @func
    def single(x: Tensor[(8, 16), "f32"]):
        for _ in range(3):
            x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def contiguous(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
        return tf.mul(x, x)

    @func
    def separated(x: Tensor[(8, 16), "f32"]):
        for _ in range(2):
            for _ in range(3):
                x = tf.add(x, x)
            x = tf.mul(x, x)
        return tf.mul(x, x)
