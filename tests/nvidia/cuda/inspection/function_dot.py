# RUN: roundtrip %s:static_online_attend
# RUN: dot %s:static_online_attend | filecheck %s
# CHECK-NOT: TupleType(
# CHECK: [[LOOP:n[0-9]+]] [label="LoopRegion", fillcolor="#ffffff"];
# CHECK-NOT: -> [[LOOP]]
# CHECK-NOT: TupleType(

"""The simple DOT graph renders the attention loop as an opaque leaf."""

from tests.nvidia.cuda.ir.core.Inputs.gqa_static import static_online_attend as static_online_attend
