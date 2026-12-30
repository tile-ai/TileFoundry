# RUN: roundtrip %s:_SplitLastAxis.last_axis
# RUN: tilefoundry analyze %s:_SplitLastAxis.last_axis %t.last.json --compute-cost --performance --json
# RUN: json_facts %t.last.json | filecheck %s --check-prefix=SPLIT --match-full-lines
# RUN: tilefoundry analyze %s:_SplitStripMajor.strip_major %t.strip.json --compute-cost --performance --json
# RUN: json_facts %t.strip.json | filecheck %s --check-prefix=SPLIT --match-full-lines

# SPLIT: $.functions[0].function_records["compute-cost"].flops.bf16.per_unit[0] = 3145728
# SPLIT: $.functions[0].function_records["compute-cost"].flops.bf16.total = 402653184
# SPLIT: $.functions[0].function_records.performance.timeline.end_ns = 1206

from tests.nvidia.cuda.Inputs.analysis.split_gemm_last_axis import _SplitLastAxis as _SplitLastAxis
from tests.nvidia.cuda.Inputs.analysis.split_gemm_strip_major import (
    _SplitStripMajor as _SplitStripMajor,
)
