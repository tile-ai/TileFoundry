# RUN: tilefoundry schedule facts --target nvidia.h200_sxm %t.facts 2>&1 | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: diff %t.facts tests/nvidia/cuda/schedule/Inputs/h200.facts.txt
# RUN: not tilefoundry schedule facts T.cuda.sm90.Unknown --target nvidia.h200_sxm %t.unknown 2>&1 | filecheck %s --check-prefix=OP
# RUN: not diff %t.unknown %t.unknown
# RUN: not tilefoundry schedule facts T.cuda.sm90.Wgmma --target nvidia.unknown %t.target 2>&1 | filecheck %s --check-prefix=TARGET
# RUN: not diff %t.target %t.target
# QUIET-NOT: {{.+}}
# OP: {{^}}tilefoundry: error: {{.*}}unknown op 'T.cuda.sm90.Unknown'
# TARGET: {{^}}tilefoundry: error: {{.*}}unknown target identity 'nvidia.unknown'

"""The schedule facts of every H200 instruction, and the refusals of unknown names."""
