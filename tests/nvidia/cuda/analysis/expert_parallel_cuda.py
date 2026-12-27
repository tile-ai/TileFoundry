# RUN: tilefoundry autodiff %s:ExpertParallel %t.py --wrt tokens,w
# RUN: analyze %t.py:ExpertParallelBackward --dim n=4 --cli-source %t.py:ExpertParallelBackward | filecheck %s --check-prefix=CASE0
# RUN: analyze %t.py:ExpertParallelForward --dim n=4 --cli-source %t.py:ExpertParallelForward | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:ExpertParallel --dim n=4 --cli-source %s:ExpertParallel | filecheck %s --check-prefix=CASE2
# RUN: analyze %s:ExpertParallel --dim n=8 --cli-source %s:ExpertParallel | filecheck %s --check-prefix=CASE3

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "calls": [
# CASE0: {
# CASE0: "memory": {
# CASE0: "communication": {
# CASE0: "gpu": {
# CASE0: "logical": {
# CASE0: "read": 256,
# CASE0: "write": 256{{$}}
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
# CASE0: "read": 256,
# CASE0: "write": 256{{$}}
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: "value": "{{v[0-9]+}}:{{[0-9]+}}"
# CASE0: },
# CASE0: ],
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 3104,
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
# CASE1-NEXT: "peak_bytes": 2080,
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
# CASE2: "read": 256,
# CASE2: "write": 256{{$}}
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
# CASE2: "read": 256,
# CASE2: "write": 256{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: "value": "received:{{[0-9]+}}"
# CASE2: },
# CASE2: {
# CASE2: "memory": {
# CASE2: "communication": {
# CASE2: "gpu": {
# CASE2: "logical": {
# CASE2: "read": 512,
# CASE2: "write": 512{{$}}
# CASE2: },
# CASE2: "per_unit": [
# CASE2: {
# CASE2: "read": 256,
# CASE2: "write": 256{{$}}
# CASE2: },
# CASE2: {
# CASE2: "read": 0,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 512,
# CASE2: "write": 512{{$}}
# CASE2: }
# CASE2: }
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
# CASE2-NEXT: "peak_bytes": 1824,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

# CASE3: "allocation_over_bound": [],
# CASE3: "functions": [
# CASE3: {
# CASE3: "function_records": {
# CASE3: "memory": {
# CASE3: "errors": [],
# CASE3: "peaks": [
# CASE3: {
# CASE3: "capacity_bytes": 141000000000,
# CASE3-NOT: "memory_level":
# CASE3: "memory_level": "gmem",
# CASE3-NEXT: "peak_bytes": 2880,
# CASE3: "persistent_bytes": 832{{$}}
# CASE3: }
# CASE3-NOT: "memory_level":
# CASE3: ],
# CASE3: },
# CASE3: },
# CASE3: }
# CASE3: ],

"""The expert-parallel program of the core fixtures, declared for a two-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.expert_parallel import ExpertParallel
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

ExpertParallel = replace(
    ExpertParallel,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*ExpertParallel.topologies, Topology("cta", 1)),
)
