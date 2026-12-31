# RUN: roundtrip %s:Staged.main
# RUN: tilefoundry check %s:Staged.main --inputs random --out output --fn nan_inf --dim BT=8 | filecheck %s --check-prefix=PASS
# RUN: tilefoundry check %s:Rooted.main --inputs random --out output --fn nan_inf --dim BT=8 | filecheck %s --check-prefix=PASS
# RUN: evaluate %s:Rooted %s:Staged --dim BT=8
# RUN: not tilefoundry check %s:Staged.main --inputs random --out output --fn nan_inf --dim BTT=8 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not tilefoundry check %s:DeadScratch.main --inputs random --out output --fn nan_inf --dim BT=8 2>&1 | filecheck %s --check-prefix=DEAD
# PASS: PASS
# UNKNOWN: has no dimension named ['BTT']; the dimensions it reaches are BT (stage)
# DEAD: no function it reaches declares a dimension

from tests.core.Inputs.logical.callee_dim import DeadScratch as DeadScratch
from tests.core.Inputs.logical.callee_dim import Rooted as Rooted
from tests.core.Inputs.logical.callee_dim import Staged as Staged
