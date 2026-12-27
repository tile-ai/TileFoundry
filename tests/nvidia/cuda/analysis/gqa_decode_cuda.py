# RUN: analyze %s:GqaOnline._ctx_combine --cli-source %s:GqaOnline._ctx_combine | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:GqaOnline._ctx_partials --dim ctx_len=128 --cli-source %s:GqaOnline._ctx_partials | filecheck %s --check-prefix=CASE1
# RUN: analyze %s:GqaOnline.gqa_online_attend --dim ctx_len=128 --cli-source %s:GqaOnline.gqa_online_attend | filecheck %s --check-prefix=CASE2

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 291968,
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
# CASE1-NEXT: "peak_bytes": 4483072,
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
# CASE2: "function_records": {
# CASE2: "memory": {
# CASE2: "peaks": [
# CASE2: {
# CASE2-NOT: "memory_level":
# CASE2: "memory_level": "gmem",
# CASE2-NEXT: "peak_bytes": 282688,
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

"""The GQA decode Module of the core fixtures, declared for a CUDA target."""

from dataclasses import replace

from tests.core.fixtures.placed.gqa_decode import GqaOnline
from tilefoundry_nvidia import cuda

GqaOnline = replace(GqaOnline, target=cuda.Target("nvidia.h200_sxm"))
