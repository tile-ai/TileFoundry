# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT

# CASE0_IMAGE: 1895c9caffd4cc18def062d68bbdd9df2e72aca76010760f4d1c86e1de3f2de6
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"

from tests.apple.ane.schedule.Inputs.ffn import Program as Program
