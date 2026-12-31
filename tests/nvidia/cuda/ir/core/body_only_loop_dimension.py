# RUN: roundtrip %s:_LoopOnly
# RUN: not tilefoundry analyze %s:_LoopOnly 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s:_LoopOnly --dim loop_ctx=8 | filecheck %s --check-prefix=SHORT
# RUN: tilefoundry analyze %s:_LoopOnly --dim loop_ctx=512 | filecheck %s --check-prefix=LONG

# UNBOUND: loop_ctx is declared as [1, 4096]; bind it with --dim loop_ctx=EXTENT

# SHORT: x: Tensor[(8,), "f32"]
# SHORT-NEXT: ) -> Tensor[(8,), "f32"]:
# SHORT: for _ in range(8):

# LONG: x: Tensor[(8,), "f32"]
# LONG-NEXT: ) -> Tensor[(8,), "f32"]:
# LONG: for _ in range(512):

from tests.nvidia.cuda.ir.core.Inputs.body_only_loop_dimension import _LoopOnly as _LoopOnly
