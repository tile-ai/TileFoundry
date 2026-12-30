# RUN: roundtrip %s:Mod.leaf
# RUN: tilefoundry check %s:Mod.leaf --device cpu --inputs random --weights random --out output --fn nan_inf | filecheck %s --check-prefix=LAZY
# RUN: tilefoundry check %s:Small.leaf --inputs random --out output --fn nan_inf | filecheck %s --check-prefix=LAZY
# RUN: not tilefoundry check %s:Small --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING
# RUN: tilefoundry check %s:SmallTwin --inputs random --weights random --out output --fn equal | filecheck %s --check-prefix=TWIN
# LAZY: PASS
# MISSING: missing declared weight 'w'
# TWIN: reference: evaluator on Small.entry
# TWIN: PASS

from tests.nvidia.cuda.analysis.leaf_weights import Mod as Mod
from tests.nvidia.cuda.analysis.leaf_weights import Small as Small
from tests.nvidia.cuda.analysis.leaf_weights import SmallTwin as SmallTwin
