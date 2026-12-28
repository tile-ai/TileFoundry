# RUN: tilefoundry analyze %s:PaletteCost %t.cost.json --compute-cost --memory --performance --topology engine --json
# RUN: json_facts %t.cost.json | filecheck %s --check-prefix=COST --match-full-lines
# COST-DAG: $.functions[0].calls[1].performance.timeline.end_ns = 3301
# COST-DAG: $.functions[0].calls[1].performance.timeline.start_ns = 0
# COST-DAG: $.functions[0].calls[1]["compute-cost"].other_ops.ane_td.total = 1
# COST-DAG: $.functions[0].calls[3].memory.operands[1].read = 128
# COST-DAG: $.functions[0].calls[3].performance.timeline.end_ns = 6603
# COST-DAG: $.functions[0].calls[3].performance.timeline.start_ns = 3301
# COST-DAG: $.functions[0].calls[3]["compute-cost"].flops.f16.total = 8192
# COST-DAG: $.functions[0].calls[3]["compute-cost"].other_ops.ane_td.total = 1
# COST-DAG: $.functions[0].calls[5].memory.operands[1].read = 192
# COST-DAG: $.functions[0].calls[5].performance.timeline.end_ns = 9905
# COST-DAG: $.functions[0].calls[5].performance.timeline.start_ns = 6603
# COST-DAG: $.functions[0].calls[5]["compute-cost"].flops.f16.total = 8192
# COST-DAG: $.functions[0].calls[5]["compute-cost"].other_ops.ane_td.total = 1
# COST-DAG: $.functions[0].calls[7].memory.operands[1].read = 256
# COST-DAG: $.functions[0].calls[7].performance.timeline.end_ns = 13207
# COST-DAG: $.functions[0].calls[7].performance.timeline.start_ns = 9905
# COST-DAG: $.functions[0].calls[7]["compute-cost"].flops.f16.total = 8192
# COST-DAG: $.functions[0].calls[7]["compute-cost"].other_ops.ane_td.total = 1
# COST-DAG: $.functions[0].calls[9].memory.traffic.gmem.total.write = 512
# COST-DAG: $.functions[0].calls[9]["compute-cost"].other_ops = {}
# COST-DAG: $.functions[0].function_records.memory.lifetimes[1].binding = "w4"
# COST-DAG: $.functions[0].function_records.memory.lifetimes[1].bytes = 128
# COST-DAG: $.functions[0].function_records.memory.lifetimes[1].persistent = true
# COST-DAG: $.functions[0].function_records.memory.lifetimes[2].binding = "w6"
# COST-DAG: $.functions[0].function_records.memory.lifetimes[2].bytes = 192
# COST-DAG: $.functions[0].function_records.memory.lifetimes[2].persistent = true
# COST-DAG: $.functions[0].function_records.memory.lifetimes[3].binding = "w8"
# COST-DAG: $.functions[0].function_records.memory.lifetimes[3].bytes = 256
# COST-DAG: $.functions[0].function_records.memory.lifetimes[3].persistent = true

# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: not emit %t.case0.py 2>&1 | filecheck %s --check-prefix=CASE0_REFUSED

# CASE0_REFUSED: src: channel stride 32 bytes must be a multiple of 64

from tests.apple.ane.schedule.Inputs.conv_palette_cost import PaletteCost as PaletteCost
