# RUN: roundtrip %s:Root
# RUN: as_script %s:Root > %t.authored
# RUN: as_script %s:Root > %t.expected
# RUN: not tilefoundry scaffold %s:Root . 2>&1 | filecheck %s
# RUN: diff %t.authored %t.expected
# CHECK: scaffold: output directory . must be empty

from tests.nvidia.cuda.scaffold.Inputs.hir_moe import Root as Root
