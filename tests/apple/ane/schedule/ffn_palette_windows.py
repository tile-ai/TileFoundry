# RUN: tilefoundry schedule finalize %s:Palette6 %t.case0.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=PALETTE6
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:Palette8 %t.case1.py
# RUN: image_sha256 %t.case1.py | filecheck %s --check-prefix=PALETTE8
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py

# PALETTE8: 829cacaea9b82d1b1fc260a09759bec501f153bcc0145872a96a95c5a335aac2
# PALETTE6: 82742b97f90fcccde9dd80f5ad6da5fcba2d51e79a84c62f7b6158a163c500d4

from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette6 as Palette6
from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette8 as Palette8
