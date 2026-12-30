# RUN: roundtrip %s:SplitFieldTypes
# RUN: evaluate %s:SplitFieldTypes %s:SplitFieldReference
# RUN: tilefoundry analyze %s:TestSplitRebuildsResultLayouts0 | filecheck %s --check-prefix=LAYOUT0
# RUN: tilefoundry analyze %s:TestSplitRebuildsResultLayouts1 | filecheck %s --check-prefix=LAYOUT1

# LAYOUT0: result =
# LAYOUT0: # Tuple[Tensor[(4, 8), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(4, 8), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(4, 8), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}], Tensor[(4, 8), "{{[^"\n]+}}"{{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT0-NEXT: return result
# LAYOUT1: result =
# LAYOUT1: # Tuple[Tensor[(16, 4), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 4, 4), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}], Tensor[(16, 4), "{{[^"\n]+}}", ShardLayout( layout=Layout((4, 4, 4), {{.*}}), attrs=(S(0),), mesh={{.*?}}){{(?:, "[^"]+")?}}]]{{$}}
# LAYOUT1-NEXT: return result

# RUN: evaluate %s:ThreeColumnsValue %s:ThreeColumnsValueReference --rtol 1e-05 --atol 1e-05

# RUN: not as_script %s:AxisOutOfRange 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: tilefoundry analyze %s:NegativeAxis | filecheck %s --check-prefix=TYPE1
# RUN: not as_script %s:NegativeSplits 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: not as_script %s:ZeroSplits 2>&1 | filecheck %s --check-prefix=ERROR4


# ERROR0: {{^}}VerifyError: {{.*}}{{axis 2 out of range}}
# TYPE1: result =
# TYPE1: # Tuple[Tensor[(4, 4), "f32"], Tensor[(4, 4), "f32"]]{{$}}
# TYPE1-NEXT: return result
# ERROR2: {{^}}VerifyError: {{.*}}{{num_splits must be positive, got -2}}
# ERROR4: {{^}}VerifyError: {{.*}}{{num_splits must be positive, got 0}}


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AxisOutOfRange:

    @func
    def run(x0: Tensor[(4, 8), 'f32']):
        result = tf.split(x0, axis=2, num_splits=2)
        return result


@module(entry='run', target=cpu.Target())
class NegativeAxis:

    @func
    def run(x0: Tensor[(4, 8), 'f32']):
        result = tf.split(x0, axis=-1, num_splits=2)
        return result


@module(entry='run', target=cpu.Target())
class NegativeSplits:

    @func
    def run(x0: Tensor[(4, 8), 'f32']):
        result = tf.split(x0, axis=0, num_splits=-2)
        return result




@module(entry='run', target=cpu.Target())
class ZeroSplits:

    @func
    def run(x0: Tensor[(4, 8), 'f32']):
        result = tf.split(x0, axis=0, num_splits=0)
        return result


@module(entry='run', target=cpu.Target())
class ThreeColumnsValue:

    @func
    def run(x0: Tensor[(4, 6), 'f32']):
        v0 = tf.split(x0, axis=1, num_splits=3)
        return v0


@module(entry='run', target=cpu.Target())
class ThreeColumnsValueReference:

    @func
    def run(x0: Tensor[(4, 6), 'f32']):
        return (x0[:, :2], x0[:, 2:4], x0[:, 4:6])


@module(entry='run', target=cpu.Target())
class TestSplitRebuildsResultLayouts0:

    @func
    def run(x0: Tensor[(16, 8), 'f32']):
        result = tf.split(x0, axis=0, num_splits=4)
        return result


@module(entry='run', target=cpu.Target())
class TestSplitRebuildsResultLayouts1:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(16, 8), 'f32', (4 @ gpu.g, 4, 8)]):
        result = tf.split(x0, axis=1, num_splits=2)
        return result


@module(entry="run", target=cpu.Target())
class SplitFieldTypes:
    gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))

    @func
    def consume(parts: Tuple[
        Tensor[(8, 2), "f32", (4 @ gpu.g, 2, 2), "rmem"],
        Tensor[(8, 2), "f32", (4 @ gpu.g, 2, 2), "rmem"],
    ]):
        return parts[0], parts[1]

    @func
    def run(x: Tensor[(8, 4), "f32", (4 @ gpu.g, 2, 4), "rmem"]):
        return consume(tf.split(x, axis=1, num_splits=2))


@module(entry="run", target=cpu.Target())
class SplitFieldReference:
    @func
    def run(x: Tensor[(8, 4), "f32"]):
        return x[:, :2], x[:, 2:]
