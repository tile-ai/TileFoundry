# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE

# CASE0_IMAGE: abf8416b20468ea35d2a6360b3e3601765d6f1f7cf4f3ab7fa97955c04032594

from tests.apple.ane.schedule.Inputs.binary_subnormal import Program as Program
