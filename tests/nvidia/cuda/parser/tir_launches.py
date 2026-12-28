# RUN: roundtrip %s:Root | filecheck %s

# CHECK: launch(child.run,

from tests.nvidia.cuda.scaffold.Inputs.tir_launches import Root as Root
