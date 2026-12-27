# RUN: tilefoundry autodiff %s:TensorParallel %t.py --wrt x,wq
# RUN: analyze %t.py:TensorParallelBackward --cli-source %t.py:TensorParallelBackward | filecheck %s --check-prefix=CASE0
# RUN: analyze %t.py:TensorParallelForward --cli-source %t.py:TensorParallelForward | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:TensorParallel --cli-source %s:TensorParallel | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 12704,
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
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 10880,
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
# CASE2: "memory": {
# CASE2: "communication": {
# CASE2: "gpu": {
# CASE2: "logical": {
# CASE2: "read": 512,
# CASE2: "write": 512{{$}}
# CASE2: },
# CASE2: "per_unit": [
# CASE2: {
# CASE2: "read": 512,
# CASE2: "write": 512{{$}}
# CASE2: },
# CASE2: {
# CASE2: "read": 0,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 1024,
# CASE2: "write": 1024{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: "value": "o:{{[0-9]+}}"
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
# CASE2: "read": 512,
# CASE2: "write": 512{{$}}
# CASE2: },
# CASE2: {
# CASE2: "read": 0,
# CASE2: "write": 0{{$}}
# CASE2: }
# CASE2: ],
# CASE2: "total": {
# CASE2: "read": 1024,
# CASE2: "write": 1024{{$}}
# CASE2: }
# CASE2: }
# CASE2: },
# CASE2: },
# CASE2: "value": "d:{{[0-9]+}}"
# CASE2: },
# CASE2: ],
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 8064,
# CASE2: },
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "rmem",
# CASE2-NEXT: "peak_bytes": 0,
# CASE2: }
# CASE2-NOT: "memory_level":
# CASE2: ],
# CASE2: },
# CASE2: },
# CASE2: }
# CASE2: ],

"""The megatron block program of the core fixtures, declared for a 2-GPU CUDA target."""

from dataclasses import replace

from tests.core.fixtures.autodiff.megatron_block import TensorParallel
from tilefoundry.dsl import Topology
from tilefoundry_nvidia import cuda

TensorParallel = replace(
    TensorParallel,
    target=cuda.Target("nvidia.h200_sxm", device_count=2),
    topologies=(*TensorParallel.topologies, Topology("cta", 1)),
)
