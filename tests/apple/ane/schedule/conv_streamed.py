# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=COEFFICIENTS
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py

# COEFFICIENTS: 7de196e81e8fedf2bf0fd0beac0a25cd1eb3e993da080f3a8fce5e51597a650b

from tests.apple.ane.schedule.Inputs.conv_streamed import Program as Program
