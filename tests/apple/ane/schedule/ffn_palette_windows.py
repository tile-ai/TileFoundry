# RUN: tilefoundry schedule finalize %s:Palette6 %t.case0.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=PALETTE6
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:Palette8 %t.case1.py
# RUN: image_sha256 %t.case1.py | filecheck %s --check-prefix=PALETTE8
# RUN: as_script %t.case1.py > %t.case1.printed.py
# RUN: diff %t.case1.py %t.case1.printed.py

# PALETTE8: a1f5997cd219f21923c0fbfea5e4049dafd21653e0c9e2e869f4a9afe6896185
# PALETTE6: 55a16a79b5b3d5dedd02351a7d1ae18d5d24334db2814aa32d60c67e75859dca

from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette6 as Palette6
from tests.apple.ane.schedule.Inputs.ffn_palette_windows import Palette8 as Palette8
