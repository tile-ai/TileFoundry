# RUN: analyze %s:Weighted.scaled --cli-source %s:Weighted.scaled | filecheck %s --check-prefix=CASE0

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 1348,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 8,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

"""The placed weighted product of the core fixtures, declared for a CUDA target."""

from dataclasses import replace

from tests.core.fixtures.placed.weighted_twin import Weighted
from tilefoundry_nvidia import cuda

Weighted = replace(Weighted, target=cuda.Target("nvidia.h200_sxm"))
