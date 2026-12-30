# RUN: roundtrip %s:GqaOnline
# RUN: not tilefoundry analyze %s:GqaOnline --dim ctx_len=32.0 2>&1 | filecheck %s --check-prefix=INVALID_DIM

# INVALID_DIM: tilefoundry: error: --dim ctx_len: every value must be an integer, got '32.0'

# RUN: not tilefoundry check %s:GqaOnline --weights random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=NO_INPUTS
# RUN: not tilefoundry check %s:GqaOnline --inputs random --out output --fn nan_inf --json %t/missing/report.json 2>&1 | filecheck %s --check-prefix=BAD_OUTPUT
# RUN: not tilefoundry check %s:GqaOnline --device cpu --inputs random --weights random --dim ctx_len=64 --out output --fn rel_l2 --max 1 2>&1 | filecheck %s --check-prefix=NO_REFERENCE
# RUN: tilefoundry check %s:GqaOnline --device cpu --inputs random --weights random --dim ctx_len=64,4096 --out output --fn nan_inf | filecheck %s --check-prefix=CHECK_TEXT
# RUN: tilefoundry check %s:GqaOnline --device cpu --inputs random --weights random --dim ctx_len=0,64,4096,32768 --out output --fn nan_inf --json %t.dispatch.json
# RUN: json_facts %t.dispatch.json --key /runs | filecheck %s --check-prefix=DISPATCH --match-full-lines
# RUN: not tilefoundry check %s:GqaOnline --device cpu --inputs random --weights random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: not tilefoundry check %s:GqaOnline --device cpu --inputs random --weights random --dim ctx_len=262145 --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=OUTSIDE
# RUN: not tilefoundry analyze %s:GqaOnline --dim ctx_len=262145 2>&1 | filecheck %s --check-prefix=UNCOVERED
# RUN: not tilefoundry analyze %s:GqaOnline --dim ctx_len=4104 --dim batch=4 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not tilefoundry check %s:GqaOnline --dim batch=4 --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING
# RUN: evaluate %s:EmptyCache %s:Decode
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=1 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=32 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=37 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=64 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=256 --rtol 0.02 --atol 0.02
# RUN: evaluate %s:Decode %s:Reference --dim ctx_len=4104 --rtol 0.02 --atol 0.02
# RUN: not evaluate %s:Decode %s:Reference --dim ctx_len=4097 2>&1 | filecheck %s --check-prefix=UNALIGNED

# NO_INPUTS: no inputs stated
# BAD_OUTPUT: usage: tilefoundry check
# BAD_OUTPUT: report.json: its parent directory does not exist
# NO_REFERENCE: with no reference to compare against
# CHECK_TEXT: reference: none
# CHECK_TEXT: nan 0 inf 0
# CHECK_TEXT: variant:   head_on_cta  ctx_len$0_4096  (ctx_len in [0, 4096])
# UNBOUND: still states DimVar(name='ctx_len'
# UNBOUND: bind it with --dim
# OUTSIDE: declares no variant covering ctx_len=262145
# OUTSIDE: 4097, 262144]
# DISPATCH: $ length = 4
# DISPATCH: $[0].dims.ctx_len = 0
# DISPATCH: $[0].variant.display_name = "head_on_cta"
# DISPATCH: $[0].variant.signature = "ctx_len$0_4096"
# DISPATCH: $[1].dims.ctx_len = 64
# DISPATCH: $[1].variant.display_name = "head_on_cta"
# DISPATCH: $[1].variant.signature = "ctx_len$0_4096"
# DISPATCH: $[2].dims.ctx_len = 4096
# DISPATCH: $[2].variant.display_name = "head_on_cta"
# DISPATCH: $[2].variant.signature = "ctx_len$0_4096"
# DISPATCH: $[3].dims.ctx_len = 32768
# DISPATCH: $[3].variant.display_name = "ctx_split_kv"
# DISPATCH: $[3].variant.signature = "ctx_len$4097_262144"

# UNCOVERED: 'gqa_online_attend' declares no variant covering ctx_len=262145; its variants cover ctx_len in [0, 4096]; ctx_len in [4097, 262144]
# UNKNOWN: 'gqa_online_attend' has no dimension named ['batch']; the dimensions it reaches are ctx_len (gqa_online_attend){{$}}
# MISSING: error: 'gqa_online_attend' selects a variant on 'ctx_len', which was not given a size
# UNALIGNED: EvalError: {{.*}}op=Reshape: shape {{.*}} is invalid for input of size

from tests.core.ir.core.Inputs.gqa_decode import Decode as Decode
from tests.core.ir.core.Inputs.gqa_decode import EmptyCache as EmptyCache
from tests.core.ir.core.Inputs.gqa_decode import GqaOnline as GqaOnline
from tests.core.ir.core.Inputs.gqa_decode import Reference as Reference
