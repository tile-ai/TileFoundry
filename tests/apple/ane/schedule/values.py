# RUN: evaluate %s:AveragePoolInside %s:AveragePoolInsideReference
# RUN: evaluate %s:UnaryTie %s:UnaryMeasured
# RUN: evaluate %s:MaxPoolCeil %s:MaxPoolCeilReference
# RUN: evaluate %s:ReduceDropped %s:ReduceDroppedReference
# RUN: evaluate %s:MatrixBias %s:MatrixBiasReference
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
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_apple import ane


@module(entry="run", target=cpu.Target())
class MatrixBiasReference:
    @func
    def run(a: Tensor[(8, 16), "f16"], w: Tensor[(16, 5), "f16"], b: Tensor[(5,), "f16"]):
        y = tf.matmul(tf.cast(a, "f32"), tf.cast(w, "f32")) + tf.cast(b, "f32")
        return tf.cast(y, "f16")


@module(entry="run", target=cpu.Target())
class ReduceDroppedReference:
    @func
    def run(x: Tensor[(1, 2, 3, 4), "f16"]):
        return tf.cast(tf.reduce(tf.cast(x, "f32"), axes=(2, 3), keepdim=False, kind=ReduceKind.SUM), "f16")


@module(entry="run", target=cpu.Target())
class MaxPoolCeilReference:
    @func
    def run(x: Tensor[(1, 2, 5, 6), "f16"]):
        return tf.max_pool2d(x, kernel_size=(3, 3), stride=(2, 2), ceil_mode=True)


@module(entry="run", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class UnaryTie:
    unary = UnaryOrder

    @func
    def run():
        x = tf.stack((
            tf.cast(-4.0, "f16"), tf.cast(-3.0, "f16"), tf.cast(-2.0, "f16"), tf.cast(-1.0, "f16"),
            tf.cast(0.0, "f16"), tf.cast(1.0, "f16"), tf.cast(2.0, "f16"), tf.cast(0.00048828125, "f16"),
        ), axis=0)
        return unary(tf.reshard(tf.reshape(x, (1, 1, 1, 8)), (1, 1, 1, 8), "gmem"))


@module(entry="run", target=cpu.Target())
class UnaryMeasured:
    @func
    def run():
        y = tf.stack((
            tf.cast(9.0, "f16"), tf.cast(4.0, "f16"), tf.cast(1.0, "f16"), tf.cast(0.0, "f16"),
            tf.cast(1.0, "f16"), tf.cast(4.0, "f16"), tf.cast(9.0, "f16"), tf.cast(1.001953125, "f16"),
        ), axis=0)
        return tf.reshape(y, (1, 1, 1, 8))


@module(entry="run", target=cpu.Target())
class AveragePoolInsideReference:
    @func
    def run(x: Tensor[(1, 2, 5, 6), "f16"]):
        x = tf.cast(x, "f32")
        b = tf.zeros(Tensor[(2,), "f32"])
        w = tf.full_like(tf.zeros(Tensor[(2, 1, 3, 3), "f32"]), value=1.0)
        counts = tf.conv2d(tf.full_like(x, value=1.0), w, b, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2)
        sums = tf.conv2d(x, w, b, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2)
        reciprocal = tf.cast(tf.cast(1.0 / counts, "f16"), "f32")
        return tf.cast(sums * reciprocal * 1.0000009536743164, "f16")
