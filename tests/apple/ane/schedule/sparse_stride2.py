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

# PALETTE_GELU: fd65daf72bb9db2be28bc20538565179cfadd9aafb3d4323d55aca2a8cc887bb
# PALETTE_BIAS: 9bec1291e444f71eb0e30e2a51ea6deeed29c0b64905482aacdfe9a38d762b56
# PALETTE_PADDED: f5bad09feffb26574bc064b9701a53dc06ffc01d9023c11281428103202edcc5
# FP16_PADDED: fd17554a7e886fc85cf23a7c89a6046f4439de0971497950f1d07628d7f6088e
# FP16_STRIDE: 2070decc6be33c5bfdee4c6eb0927ace9c201c25f6509d2d2f81e8bd7509c846

from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Padded as Fp16Padded
from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Stride as Fp16Stride
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteBias as PaletteBias
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteGelu as PaletteGelu
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PalettePadded as PalettePadded
