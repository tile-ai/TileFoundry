# RUN: roundtrip %s:Stage0
# RUN: not tilefoundry autodiff %s:Stage0 --wrt table,wn1,wq,wk,wv,gq,gk,wo,wn2,wr,wg,wu,wd --recompute FlashAttention0 2>&1 | filecheck %s --check-prefix=RULE
# RUN: tilefoundry autodiff %s:Stage0 %t.stage.py --wrt table,wn1,wq,wk,wv,gq,gk,wo,wn2,wr,wg,wu,wd
# RUN: filecheck %s --check-prefix=STAGE --input-file %t.stage.py
# RUN: tilefoundry autodiff %s:Stage0 --wrt table,wn1,wq,wk,wv,gq,gk,wo,wn2,wr,wg,wu,wd --saved | filecheck %s --check-prefix=STAGE_SAVED
# RUN: tilefoundry autodiff %s:Stage0 --wrt table,wn1,wq,wk,wv,gq,gk,wo,wn2,wr,wg,wu,wd --recompute Layer0 %t.layer.py

# RULE: 'FlashAttention0' has an autodiff rule
# STAGE: class FlashAttention0:
# STAGE: class CPAttention0Forward:
# STAGE-NEXT: attention = FlashAttention0
# STAGE_SAVED: saved shape bytes
# STAGE_SAVED-NOT: topk[0]

# RUN: tilefoundry autodiff %s:StackedCompositeStage --wrt q,k,v %t.stack.py
# RUN: gradients %s:StackedCompositeStage %t.stack.py:StackedCompositeStageForward %t.stack.py:StackedCompositeStageBackward --wrt q,k,v --rtol 1e-4 --atol 1e-5
# RUN: tilefoundry autodiff %s:StackedCompositeStage --wrt q,k,v --recompute StackedCompositeStage %t.recomputed.py
# RUN: gradients %s:StackedCompositeStage %t.recomputed.py:StackedCompositeStageForward %t.recomputed.py:StackedCompositeStageBackward --wrt q,k,v --rtol 1e-4 --atol 1e-5
# RUN: tilefoundry autodiff %s:StackedCompositeStage --wrt q,k,v --saved | filecheck %s --check-prefix=STACK
# RUN: tilefoundry autodiff %s:StackedCompositeStage --wrt q,k,v --recompute StackedCompositeStage --saved | filecheck %s --check-prefix=RECOMPUTED

# STACK-NOT: (2, 2, 16, 64)
# STACK: (2, 2, 16, 2, 16)
# STACK-NOT: (2, 2, 16, 64)
# STACK: (2, 2, 4, 16)
# STACK-NOT: (2, 2, 16, 64)
# RECOMPUTED-NOT: (2, 2, 16, 2, 16)
# RECOMPUTED-NOT: (2, 2, 16, 64)
# RECOMPUTED: (2, 2, 4, 16)
# RECOMPUTED-NOT: (2, 2, 16, 2, 16)
# RECOMPUTED-NOT: (2, 2, 16, 64)

"""CPAttention autodiff preserves the custom rule and supports stage recompute."""

from tests.nvidia.cuda.analysis.Inputs.cp_attention import (
    StackedCompositeStage as StackedCompositeStage,
)
from tests.nvidia.cuda.analysis.Inputs.cp_attention import Stage0 as Stage0
