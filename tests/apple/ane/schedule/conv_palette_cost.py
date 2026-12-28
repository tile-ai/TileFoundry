# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: not emit %t.case0.py 2>&1 | filecheck %s --check-prefix=CASE0_REFUSED

# CASE0_REFUSED: src: channel stride 32 bytes must be a multiple of 64

from tests.apple.ane.schedule.Inputs.conv_palette_cost import PaletteCost as PaletteCost
