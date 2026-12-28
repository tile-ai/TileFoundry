# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=COEFFICIENTS
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py

# COEFFICIENTS: b884712d94c3996cb6abe955404a30ffd6f0591510c30c90eadc003928ea9cd8

from tests.apple.ane.schedule.Inputs.conv_streamed import Program as Program
