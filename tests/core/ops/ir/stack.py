# RUN: roundtrip %s:TestStackResultHasFreshLayout0
# RUN: tilefoundry analyze %s:TestStackResultHasFreshLayout0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestStackShiftsSplitPastAxis0 | filecheck %s --check-prefix=LAYOUT1
# RUN: tilefoundry analyze %s:TestStackCarriesUniformPartial0 | filecheck %s --check-prefix=LAYOUT2

# LAYOUT0: result =
# LAYOUT0: # Tensor[(2, 2, 3), "{{[^"\n]+}}"]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tensor[(2, 2, 8), {{.*}}layout=Layout((2, 2, 4, 2), {{.*}}), attrs=(S(2),),{{.*}}]{{$}}
# LAYOUT1-NEXT: return result
# LAYOUT2: result =
# LAYOUT2: # Tensor[(2, 2, 8), {{.*}}layout=Layout((2, 2, 8), {{.*}}), attrs=(P("sum"),),{{.*}}]{{$}}
# LAYOUT2-NEXT: return result

# RUN: evaluate %s:NegativeAxisValue %s:NegativeAxisValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:AxisOutOfRange 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:IncompatibleSplitAxes 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:PartialAndPlainSlices 2>&1 | filecheck %s --check-prefix=ERROR2


# ERROR0: {{^}}VerifyError: {{.*}}{{axis -3 out of range}}
# ERROR1: {{^}}VerifyError: {{.*}}{{input 1 .*incompatible.*Reshard}}
# ERROR2: {{^}}VerifyError: {{.*}}{{input 1 does not carry Partial.*reshard}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AxisOutOfRange:

    @func
    def run(x0: Tensor[(8,), 'f32'], x1: Tensor[(8,), 'f32']):
        result = tf.stack((x0, x1), axis=-3)
        return result


@module(entry='run', target=cpu.Target())
class IncompatibleSplitAxes:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 8), 'f32', (4 @ gpu.g, 2, 8)], x1: Tensor[(8, 8), 'f32', (8, 4 @ gpu.g, 2)]):
        result = tf.stack((x0, x1), axis=0)
        return result


@module(entry='run', target=cpu.Target())
class PartialAndPlainSlices:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 8), 'f32', (8, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(8, 8), 'f32']):
        result = tf.stack((x0, x1), axis=0)
        return result




@module(entry='run', target=cpu.Target())
class NegativeAxisValue:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(2, 3), 'f32']):
        v0 = tf.stack((x0, x1), axis=-1)
        return v0


@module(entry='run', target=cpu.Target())
class NegativeAxisValueReference:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(2, 3), 'f32']):
        left = tf.reshape(x0, new_shape=(2, 3, 1))
        right = tf.reshape(x1, new_shape=(2, 3, 1))
        return tf.concat((left, right), axis=2)


@module(entry='run', target=cpu.Target())
class TestStackResultHasFreshLayout0:

    @func
    def run(x0: Tensor[(2, 3), 'f32'], x1: Tensor[(2, 3), 'f32']):
        result = tf.stack((x0, x1), axis=1)
        return result


@module(entry='run', target=cpu.Target())
class TestStackShiftsSplitPastAxis0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 8), 'f32'], x1: Tensor[(2, 8), 'f32', (2, 4 @ gpu.g, 2)]):
        result = tf.stack((x0, x1), axis=0)
        return result


@module(entry='run', target=cpu.Target())
class TestStackCarriesUniformPartial0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(2, 8), 'f32', (2, 8) @ {gpu.g @ P('sum')}], x1: Tensor[(2, 8), 'f32', (2, 8) @ {gpu.g @ P('sum')}]):
        result = tf.stack((x0, x1), axis=1)
        return result
