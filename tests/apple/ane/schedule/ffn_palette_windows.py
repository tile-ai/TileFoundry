# RUN: tilefoundry schedule finalize %s:Palette6 %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:Palette8 %t.case1.py
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py


from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette6 as Palette6
from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette8 as Palette8
