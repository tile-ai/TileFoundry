# RUN: tilefoundry schedule finalize %s:Fp16Stride %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:Fp16Padded %t.case1.py
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py
# RUN: tilefoundry schedule finalize %s:PalettePadded %t.case2.py
# RUN: as_script %t.case2.py > %t.case2.printed.py
# RUN: diff %t.case2.py %t.case2.printed.py
# RUN: tilefoundry schedule finalize %s:PaletteBias %t.case3.py
# RUN: as_script %t.case3.py > %t.case3.printed.py
# RUN: diff %t.case3.py %t.case3.printed.py
# RUN: tilefoundry schedule finalize %s:PaletteGelu %t.case4.py
# RUN: as_script %t.case4.py > %t.case4.printed.py
# RUN: diff %t.case4.py %t.case4.printed.py


from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Padded as Fp16Padded
from tests.apple.ane.schedule.Inputs.sparse_stride2 import Fp16Stride as Fp16Stride
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteBias as PaletteBias
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PaletteGelu as PaletteGelu
from tests.apple.ane.schedule.Inputs.sparse_stride2 import PalettePadded as PalettePadded
