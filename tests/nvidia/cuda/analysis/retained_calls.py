# RUN: roundtrip %s:SameModule
# RUN: tilefoundry autodiff %s:SameModule %t.SameModule.py --wrt x
# RUN: tilefoundry analyze %t.SameModule.py:SameModuleForward %t.SameModuleForward.json --memory --json
# RUN: json_facts %t.SameModuleForward.json | filecheck %s --check-prefix=SAMEMODULE-FORWARD --match-full-lines
# SAMEMODULE-FORWARD: $.functions[0].function_records.memory.peaks length = 1
# SAMEMODULE-FORWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 256
# RUN: tilefoundry analyze %t.SameModule.py:SameModuleBackward %t.SameModuleBackward.json --memory --json
# RUN: json_facts %t.SameModuleBackward.json | filecheck %s --check-prefix=SAMEMODULE-BACKWARD --match-full-lines
# SAMEMODULE-BACKWARD: $.functions[0].function_records.memory.peaks length = 1
# SAMEMODULE-BACKWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512
# RUN: tilefoundry autodiff %s:CrossModule %t.CrossModule.py --wrt x
# RUN: tilefoundry analyze %t.CrossModule.py:CrossModuleForward %t.CrossModuleForward.json --memory --json
# RUN: json_facts %t.CrossModuleForward.json | filecheck %s --check-prefix=CROSSMODULE-FORWARD --match-full-lines
# CROSSMODULE-FORWARD: $.functions[0].function_records.memory.peaks length = 1
# CROSSMODULE-FORWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512
# RUN: tilefoundry analyze %t.CrossModule.py:CrossModuleBackward %t.CrossModuleBackward.json --memory --json
# RUN: json_facts %t.CrossModuleBackward.json | filecheck %s --check-prefix=CROSSMODULE-BACKWARD --match-full-lines
# CROSSMODULE-BACKWARD: $.functions[0].function_records.memory.peaks length = 1
# CROSSMODULE-BACKWARD: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512

# RUN: tilefoundry analyze %s:CrossModule %t.cross.json --compute-cost --memory --json
# RUN: json_facts %t.cross.json | filecheck %s --check-prefix=CROSS --match-full-lines
# RUN: tilefoundry analyze %s:_Direct %t.direct.json --compute-cost --memory --json
# RUN: json_facts %t.direct.json | filecheck %s --check-prefix=DIRECT --match-full-lines
# RUN: tilefoundry analyze %s:_Twice %t.twice.json --compute-cost --memory --json
# RUN: json_facts %t.twice.json | filecheck %s --check-prefix=TWICE --match-full-lines
# RUN: tilefoundry analyze %s:_Looped %t.looped.json --compute-cost --memory --json
# RUN: json_facts %t.looped.json | filecheck %s --check-prefix=LOOPED --match-full-lines
# RUN: tilefoundry analyze %s:One %t.one.json --compute-cost --memory --json
# RUN: json_facts %t.one.json | filecheck %s --check-prefix=ONE --match-full-lines
# RUN: tilefoundry analyze %s:Unrolled %t.unrolled.json --compute-cost --memory --json
# RUN: json_facts %t.unrolled.json | filecheck %s --check-prefix=UNROLLED --match-full-lines
# RUN: tilefoundry analyze %s:Stack %t.stacked.json --compute-cost --memory --json
# RUN: json_facts %t.stacked.json | filecheck %s --check-prefix=STACKED --match-full-lines
# RUN: tilefoundry analyze %s:Stack28 %t.stack28.json --compute-cost --json
# RUN: json_facts %t.stack28.json | filecheck %s --check-prefix=STACK28 --match-full-lines
# RUN: tilefoundry analyze %s:Reaching2 %t.reach.json --memory --json
# RUN: json_facts %t.reach.json | filecheck %s --check-prefix=REACH --match-full-lines

# DIRECT: $.functions[0].calls[0].memory.traffic.gmem.total.read = 384
# DIRECT: $.functions[0].calls[0].memory.traffic.gmem.total.write = 128
# CROSS: $.functions length = 2
# CROSS: $.functions[0].calls[0].callee = "Expert.run"
# CROSS: $.functions[0].calls[0].callee_ref = "expert"
# CROSS: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 512
# CROSS: $.functions[0].function = "CrossModule.root"
# CROSS: $.functions[0].function_records["compute-cost"].flops.f32.total = 512
# CROSS: $.functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CROSS: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 384
# CROSS: $.functions[0].function_records.memory.traffic.gmem.total.read = 384
# CROSS: $.functions[0].function_records.memory.traffic.gmem.total.write = 128
# CROSS: $.functions[1].calls[0]["compute-cost"].flops.f32.total = 512
# CROSS: $.functions[1].calls[0].memory.traffic.gmem.total.read = 384
# CROSS: $.functions[1].calls[0].memory.traffic.gmem.total.write = 128
# CROSS: $.functions[1].function = "Expert.run"

# TWICE: $.functions length = 2
# TWICE: $.functions[0].calls length = 3
# TWICE: $.functions[0].calls[0].callee = "Expert.run"
# TWICE: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 512
# TWICE: $.functions[0].calls[1].callee = "Expert.run"
# TWICE: $.functions[0].calls[1]["compute-cost"].flops.f32.total = 512
# TWICE: $.functions[0].function_records["compute-cost"].flops.f32.total = 1056
# TWICE: $.functions[0].function_records.memory.peaks[0].peak_bytes = 640
# TWICE: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 384
# TWICE: $.functions[0].function_records.memory.traffic.gmem.total.read = 1024
# TWICE: $.functions[0].function_records.memory.traffic.gmem.total.write = 384

# LOOPED: $.functions length = 2
# LOOPED: $.functions[0].calls length = 1
# LOOPED: $.functions[0].calls[0]["compute-cost"].flops.f32.total = 512
# LOOPED: $.functions[0].function_records["compute-cost"].flops.f32.total = 1536
# LOOPED: $.functions[0].function_records.memory.peaks[0].peak_bytes = 640
# LOOPED: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 384
# LOOPED: $.functions[0].function_records.memory.traffic.gmem.total.read = 1152
# LOOPED: $.functions[0].function_records.memory.traffic.gmem.total.write = 384

# ONE: $.functions length = 2
# ONE: $.functions[0].function_records["compute-cost"].flops.f32.total = 4
# ONE: $.functions[0].function_records.memory.peaks[0].peak_bytes = 48
# ONE: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 32
# ONE: $.functions[0].function_records.memory.traffic.gmem.total.read = 32
# ONE: $.functions[0].function_records.memory.traffic.gmem.total.write = 16

# UNROLLED: $.functions length = 2
# UNROLLED: $.functions[0].calls length = 3
# UNROLLED: $.functions[0].function_records["compute-cost"].flops.f32.total = 12
# UNROLLED: $.functions[0].function_records.memory.peaks[0].peak_bytes = 80
# UNROLLED: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 64
# UNROLLED: $.functions[0].function_records.memory.traffic.gmem.total.read = 96
# UNROLLED: $.functions[0].function_records.memory.traffic.gmem.total.write = 48

# STACKED: $.functions length = 2
# STACKED: $.functions[0].calls length = 1
# STACKED: $.functions[0].function_records["compute-cost"].flops.f32.total = 12
# STACKED: $.functions[0].function_records.memory.peaks[0].peak_bytes = 80
# STACKED: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 64
# STACKED: $.functions[0].function_records.memory.traffic.gmem.total.read = 96
# STACKED: $.functions[0].function_records.memory.traffic.gmem.total.write = 48

# STACK28: $.functions length = 2
# STACK28: $.functions[0].calls length = 1
# STACK28: $.functions[0].function_records["compute-cost"].flops.f32.total = 112

# REACH: $.functions[0].function_records.memory.peaks[0].peak_bytes = 64
# REACH: $.functions[0].function_records.memory.peaks[0].persistent_bytes = 48

from tests.nvidia.cuda.Inputs.analysis.direct_weight_matmul import _Direct as _Direct
from tests.nvidia.cuda.Inputs.analysis.expert_called_in_loop import _Looped as _Looped
from tests.nvidia.cuda.Inputs.analysis.expert_called_twice import _Twice as _Twice
from tests.nvidia.cuda.Inputs.analysis.scaled_child_stack_3 import Stack as Stack
from tests.nvidia.cuda.Inputs.analysis.scaled_child_stack_3_reaching_2 import Stack as _Reaching2
from tests.nvidia.cuda.Inputs.analysis.scaled_child_stack_28 import Stack as _Stack28
from tests.nvidia.cuda.Inputs.logical.hir_composition import CrossModule as CrossModule
from tests.nvidia.cuda.Inputs.logical.hir_composition import SameModule as SameModule
from tests.nvidia.cuda.parser.Inputs.scaled_modules import ScaledChild
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_CTA = (Topology("cta", 132),)


Stack28 = _Stack28
Reaching2 = _Reaching2

@module(entry="fused", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class One:
    scaled = ScaledChild

    @func
    def fused(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return scaled(x)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=_CTA)
class Unrolled:
    layers = ModuleList(ScaledChild, 3)

    @func
    def run(x: Tensor[(4,), "f32"]) -> Tensor[(4,), "f32"]:
        return layers[2](layers[1](layers[0](x)))
