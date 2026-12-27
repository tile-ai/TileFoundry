# RUN: analyze %s:OneLoop | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:TwoLoops | filecheck %s --check-prefix=CASE1

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "memory": {
# CASE0: "communication": {
# CASE0: "gpu": {
# CASE0: "logical": {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: },
# CASE0: "per_unit": [
# CASE0: {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: },
# CASE0: {
# CASE0: "read": 0,
# CASE0: "write": 0{{$}}
# CASE0: }
# CASE0: ],
# CASE0: "total": {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "traffic": {
# CASE0: "gmem": {
# CASE0: "logical": {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: },
# CASE0: "per_unit": [
# CASE0: {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: },
# CASE0: {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: }
# CASE0: ],
# CASE0: "total": {
# CASE0: "read": 128,
# CASE0: "write": 128{{$}}
# CASE0: }
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "value": "moved:{{[0-9]+}}"
# CASE0: },
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1024,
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
# CASE0: "meshes": [
# CASE0: {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0: "peak_bytes": 896,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0: "peak_bytes": 640,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0: "peak_bytes": 1024,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: }
# CASE0: ],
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
# CASE1-NEXT: "peak_bytes": 1536,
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
# CASE1: "meshes": [
# CASE1: {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1: "peak_bytes": 1536,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1: "peak_bytes": 1152,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: },
# CASE1: {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1: "peak_bytes": 1536,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: },
# CASE1: }
# CASE1: ],
# CASE1: }
# CASE1: ],

"""The two microbatch schedules of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.pipeline_loops import OneLoop, TwoLoops
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

OneLoop, TwoLoops = (
    replace(
        module,
        target=cuda.Target("nvidia.h200_sxm", device_count=2),
        topologies=(*module.topologies, Topology("cta", 1)),
    )
    for module in (OneLoop, TwoLoops)
)
