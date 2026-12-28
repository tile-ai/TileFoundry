# RUN: tilefoundry schedule finalize %s:Fp16Stride %t.case0.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=FP16_STRIDE
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:Fp16Padded %t.case1.py
# RUN: image_sha256 %t.case1.py | filecheck %s --check-prefix=FP16_PADDED
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py
# RUN: tilefoundry schedule finalize %s:PalettePadded %t.case2.py
# RUN: image_sha256 %t.case2.py | filecheck %s --check-prefix=PALETTE_PADDED
# RUN: as_script %t.case2.py > %t.case2.printed.py
# RUN: diff %t.case2.py %t.case2.printed.py
# RUN: tilefoundry schedule finalize %s:PaletteBias %t.case3.py
# RUN: image_sha256 %t.case3.py | filecheck %s --check-prefix=PALETTE_BIAS
# RUN: as_script %t.case3.py > %t.case3.printed.py
# RUN: diff %t.case3.py %t.case3.printed.py
# RUN: tilefoundry schedule finalize %s:PaletteGelu %t.case4.py
# RUN: image_sha256 %t.case4.py | filecheck %s --check-prefix=PALETTE_GELU
# RUN: as_script %t.case4.py > %t.case4.printed.py
# RUN: diff %t.case4.py %t.case4.printed.py

# PALETTE_GELU: ca27fc0d53c3dad681669a28b23e8dd0fe05b8b02592000cc7d52b4914c7af82
# PALETTE_BIAS: 02686e5fe2331a50392a32c230504dc8c6ceaea9cdaa835ac223bffa54425f5a
# PALETTE_PADDED: 59f8ab0ef23522fa7a1f30cc1d7fbc82bf3e5327075b7e861ee1b46ec33acc63
# FP16_PADDED: d9fa796c35456d6de3091e61c60f6a04999996526fe60988a694239452eef0e2
# FP16_STRIDE: 43265321e876cdf67094be2c40f0c367e3b3a33bd014a09cdefd0b09d547cb0d

from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Padded as Fp16Padded
from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Stride as Fp16Stride
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteBias as PaletteBias
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteGelu as PaletteGelu
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PalettePadded as PalettePadded
