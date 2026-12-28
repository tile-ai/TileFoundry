# RUN: tilefoundry schedule finalize %s:AveragePoolInside %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: tilefoundry schedule finalize %s:MatrixBias %t.case2.py
# RUN: as_script %t.case2.py > %t.case2.printed.py
# RUN: diff %t.case2.py %t.case2.printed.py
# RUN: tilefoundry schedule finalize %s:MaxPoolCeil %t.case3.py
# RUN: as_script %t.case3.py > %t.case3.printed.py
# RUN: diff %t.case3.py %t.case3.printed.py
# RUN: tilefoundry schedule finalize %s:ReduceDropped %t.case4.py
# RUN: as_script %t.case4.py > %t.case4.printed.py
# RUN: diff %t.case4.py %t.case4.printed.py
# RUN: tilefoundry schedule finalize %s:ReduceNorm %t.case5.py
# RUN: as_script %t.case5.py > %t.case5.printed.py
# RUN: diff %t.case5.py %t.case5.printed.py
# RUN: tilefoundry schedule finalize %s:UnaryOrder %t.case6.py
# RUN: as_script %t.case6.py > %t.case6.printed.py
# RUN: diff %t.case6.py %t.case6.printed.py



from tests.apple.ane.schedule.Inputs.values import AveragePoolInside as AveragePoolInside
from tests.apple.ane.schedule.Inputs.values import MatrixBias as MatrixBias
from tests.apple.ane.schedule.Inputs.values import MaxPoolCeil as MaxPoolCeil
from tests.apple.ane.schedule.Inputs.values import ReduceDropped as ReduceDropped
from tests.apple.ane.schedule.Inputs.values import ReduceNorm as ReduceNorm
from tests.apple.ane.schedule.Inputs.values import UnaryOrder as UnaryOrder
