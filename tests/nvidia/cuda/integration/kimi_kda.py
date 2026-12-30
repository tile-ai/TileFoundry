# RUN: roundtrip %s:Kda | filecheck %s --check-prefix=SIGNATURE
# RUN: tilefoundry check %s:Kda.kda_attention --device cpu --inputs random --out output[0] --fn nan_inf --out output[1] --fn nan_inf --out output[2] --fn nan_inf --out output[3] --fn nan_inf --out output[4] --fn nan_inf | filecheck %s --check-prefix=FINITE
# RUN: tilefoundry check %s:ReferenceTwin.short_conv --device cpu --inputs random --out output[0] --fn nan_inf --out output[1] --fn equal | filecheck %s --check-prefix=WINDOW
# RUN: not tilefoundry check %s:ReferenceTwin.kda_attention --device cpu --inputs random --out output[0] --fn allclose --atol 1e-3 --rtol 0 --out output[1] --fn allclose --atol 1e-3 --rtol 0 --out output[2] --fn equal --out output[3] --fn equal --out output[4] --fn equal --json %t.state.json
# RUN: json_facts %t.state.json | filecheck %s --check-prefix=STATE --match-full-lines

# SIGNATURE-LABEL: def kda_attention(
# SIGNATURE-NOT: ctx_len
# SIGNATURE: conv_state_q: Tensor[(1, 3, 4096), "bf16"]
# SIGNATURE-NEXT: conv_state_k: Tensor[(1, 3, 4096), "bf16"]
# SIGNATURE-NEXT: conv_state_v: Tensor[(1, 3, 4096), "bf16"]
# SIGNATURE-NOT: ctx_len
# SIGNATURE: state: Tensor[(1, 32, 128, 128), "bf16"]
# SIGNATURE-NOT: ctx_len
# SIGNATURE: ):
# FINITE: output[0]   bf16[1,1,2304]
# FINITE: output[1]   bf16[1,32,128,128]
# FINITE: output[2]   bf16[1,3,4096]
# FINITE: output[3]   bf16[1,3,4096]
# FINITE: output[4]   bf16[1,3,4096]
# FINITE: {{^}}PASS
# WINDOW: output[1]   bf16[1,3,4096]
# WINDOW-NEXT: equal {{.*}}PASS
# WINDOW: {{^}}PASS
# STATE: $.runs[0].outputs[0].fns[0].passed = false
# STATE: $.runs[0].outputs[1].fns[0].passed = false
# STATE: $.runs[0].outputs[2].fns[0].passed = true
# STATE: $.runs[0].outputs[3].fns[0].passed = true
# STATE: $.runs[0].outputs[4].fns[0].passed = true

"""The published KDA decoder uses finite, fixed-size recurrent state."""

import torch

from tilefoundry import runtime
from tilefoundry_nvidia.cuda.models.kimi_linear_48b_a3b import model

KimiLinear48BA3B = model.KimiLinear48BA3B

Kda = KimiLinear48BA3B.kda



def _unused_kernel(self, *_params):
    raise AssertionError("select short_conv or kda_attention")


@runtime.module(Kda)
class ReferenceTwin:
    l2_normalize = runtime.func(_unused_kernel)
    kda_gate = runtime.func(_unused_kernel)

    @runtime.func
    def short_conv(self, x, conv_w, conv_state):
        return x, torch.cat((conv_state[:, 1:, :], x), dim=1)

    @runtime.func
    def kda_attention(self, *inputs):
        """Rerun the same layer after changing only the incoming recurrent state."""
        *prefix, state, scale = inputs
        reading = Kda.load(runtime.DictResource({}))
        return reading(*prefix, state + 1.0, scale)
