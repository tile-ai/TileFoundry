# RUN: roundtrip %s:_Weighted
# RUN: tilefoundry check %s:_Weighted --device cpu --inputs random --weights random --out output --fn nan_inf | filecheck %s --check-prefix=WEIGHTS
# RUN: not tilefoundry check %s:_Weighted --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=MISSING

# WEIGHTS: PASS
# MISSING: missing declared weight 'w'; full key 'w'; prepare produces it

from tests.core.Inputs.dsl.weighted_modules import _Weighted as _Weighted
