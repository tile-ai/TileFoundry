# RUN: tilefoundry autodiff %s:Pipeline %t.py --wrt x,w0,w1
# RUN: analyze %t.py:PipelineBackward --cli-source %t.py:PipelineBackward | filecheck %s --check-prefix=CASE0
# RUN: analyze %t.py:PipelineForward --cli-source %t.py:PipelineForward | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:Pipeline --cli-source %s:Pipeline | filecheck %s --check-prefix=CASE2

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
# CASE0: },
# CASE0: "value": "grad:{{[0-9]+}}"
# CASE0: },
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 896,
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
# CASE1-NEXT: "peak_bytes": 512,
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
# CASE2: "memory": {
# CASE2: "communication": {
# CASE2: "gpu": {
# CASE2: "logical": {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: },
# CASE2: "per_unit": [
# CASE2: {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: },
# CASE2: {
# CASE2: "read": 0,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: "traffic": {
# CASE2: "gmem": {
# CASE2: "logical": {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: },
# CASE2: "per_unit": [
# CASE2: {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: },
# CASE2: {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 128,
# CASE2: "write": 128{{$}}
# CASE2: }
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: "value": "moved:{{[0-9]+}}"
# CASE2: },
# CASE2: {
# CASE2: "memory": {
# CASE2: "footprint": {
# CASE2: "buffers": {
# CASE2: "moved": {
# CASE2: "gmem": {
# CASE2: "logical": 128,
# CASE2: "per_unit": [],
# CASE2: "total": 128{{$}}
# CASE2: }
# CASE2: },
# CASE2: "v3": {
# CASE2: "gmem": {
# CASE2: "logical": 128,
# CASE2: "per_unit": [],
# CASE2: "total": 128{{$}}
# CASE2: }
# CASE2: },
# CASE2: "w1": {
# CASE2: "gmem": {
# CASE2: "logical": 256,
# CASE2: "per_unit": [],
# CASE2: "total": 256{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: },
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
# CASE2-NEXT: "peak_bytes": 512,
# CASE2: "persistent_bytes": 384{{$}}
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: "meshes": [
# CASE2: {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2: "peak_bytes": 512,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2: "peak_bytes": 512,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2: "peak_bytes": 512,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: }
# CASE2: ],
# CASE2: }
# CASE2: ],

"""The two-stage pipeline of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.pipeline import Pipeline
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

Pipeline = replace(
    Pipeline,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*Pipeline.topologies, Topology("cta", 1)),
)
