# RUN: evaluate %s:SplitOtherAxis %s:RepeatColumnsReference
# RUN: evaluate %s:SplitBlocks %s:RepeatVectorReference
# RUN: evaluate %s:PartialSum %s:RepeatColumnsReference

# RUN: tilefoundry analyze %s:RuntimeRepeat | filecheck %s --check-prefix=RUNTIME
# RUNTIME: result = tf.repeat_interleave(window, repeats=2, axis=0)  # Tensor[(2 * rows, 4), "f32"]{{$}}

# RUN: not as_script %s:AxisOutOfRange 2>&1 | filecheck %s --check-prefix=ERROR0
# RUN: not as_script %s:CyclicSplitOnAnotherAxisFailsClosed 2>&1 | filecheck %s --check-prefix=ERROR1
# RUN: not as_script %s:CyclicSplitOnTheRepeatedAxisFailsClosed 2>&1 | filecheck %s --check-prefix=ERROR2
# RUN: tilefoundry analyze %s:PartialKeepsItsAttrs | filecheck %s --check-prefix=TYPE3
# RUN: tilefoundry analyze %s:SplitInBlocksOnTheRepeatedAxisKeepsItsAttrs | filecheck %s --check-prefix=TYPE4
# RUN: tilefoundry analyze %s:SplitOnAnotherAxisKeepsItsAttrs | filecheck %s --check-prefix=TYPE5
# RUN: roundtrip %s:SplitsKeepTheirTensorAxesOnATwoAxisMesh
# RUN: tilefoundry analyze %s:SplitsKeepTheirTensorAxesOnATwoAxisMesh | filecheck %s --check-prefix=TYPE6
# RUN: tilefoundry analyze %s:VaryingKeepsItsMeshOnTheNewShape | filecheck %s --check-prefix=TYPE7


# ERROR0: {{^}}VerifyError: {{.*}}{{out of range}}
# ERROR1: {{^}}VerifyError: {{.*}}{{axis 0 is split, but not in contiguous blocks}}
# ERROR2: {{^}}VerifyError: {{.*}}{{axis 0 is split, but not in contiguous blocks}}
# TYPE3: result =
# TYPE3: # Tensor[(4, 16), "f32", ShardLayout( layout=Layout((4, 16), (16, 1)), attrs=(P("sum"),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE3-NEXT: return result
# TYPE4: result =
# TYPE4: # Tensor[(16,), "f32", ShardLayout( layout=Layout((4, 4), (4, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE4-NEXT: return result
# TYPE5: result =
# TYPE5: # Tensor[(4, 16), "f32", ShardLayout( layout=Layout((4, 16), (16, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE5-NEXT: return result
# TYPE6: result =
# TYPE6: # Tensor[(4, 12, 8), "f32", ShardLayout( layout=Layout((2, 2, 12, 2, 4), (192, 96, 8, 4, 1)), attrs=(S(0), S(3)), mesh=Mesh((Topology("gpu", 4),), layout=Layout((2, 2), (1, 2)), names=("a", "b")), )]{{$}}
# TYPE6-NEXT: return result
# TYPE7: result =
# TYPE7: # Tensor[(4, 16), "f32", ShardLayout( layout=Layout((4, 16), (16, 1)), attrs=(V(),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# TYPE7-NEXT: return result


from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry='run', target=cpu.Target())
class AxisOutOfRange:

    @func
    def run(x0: Tensor[(4,), 'f32']):
        result = tf.repeat_interleave(x0, repeats=2, axis=5)
        return result


@module(entry='run', target=cpu.Target())
class CyclicSplitOnAnotherAxisFailsClosed:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8, 3), 'f32', (2, 4 @ gpu.g, 3)]):
        result = tf.repeat_interleave(x0, repeats=2, axis=1)
        return result


@module(entry='run', target=cpu.Target())
class CyclicSplitOnTheRepeatedAxisFailsClosed:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8,), 'f32', (2, 4 @ gpu.g)]):
        result = tf.repeat_interleave(x0, repeats=2, axis=0)
        return result


@module(entry='run', target=cpu.Target())
class PartialKeepsItsAttrs:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4, 8) @ {gpu.g @ P('sum')}]):
        result = tf.repeat_interleave(x0, repeats=2, axis=1)
        return result


@module(entry='run', target=cpu.Target())
class SplitInBlocksOnTheRepeatedAxisKeepsItsAttrs:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(8,), 'f32', (4 @ gpu.g, 2)]):
        result = tf.repeat_interleave(x0, repeats=2, axis=0)
        return result


@module(entry='run', target=cpu.Target())
class SplitOnAnotherAxisKeepsItsAttrs:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4 @ gpu.g, 8)]):
        result = tf.repeat_interleave(x0, repeats=2, axis=1)
        return result


@module(entry='run', target=cpu.Target())
class SplitsKeepTheirTensorAxesOnATwoAxisMesh:
    gpu = Mesh((Topology('gpu', 4),), layout=Layout((2, 2), (1, 2)), names=('a', 'b'))

    @func
    def run(x0: Tensor[(4, 6, 8), 'f32', (2 @ gpu.a, 2, 6, 2 @ gpu.b, 4)]):
        result = tf.repeat_interleave(x0, repeats=2, axis=1)
        return result


@module(entry='run', target=cpu.Target())
class VaryingKeepsItsMeshOnTheNewShape:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,), names=('g',))

    @func
    def run(x0: Tensor[(4, 8), 'f32', (4, 8) @ {gpu.g @ V()}]):
        result = tf.repeat_interleave(x0, repeats=2, axis=1)
        return result


@module(entry="run", target=cpu.Target())
class RuntimeRepeat:
    @func
    def run(x: Tensor[(8, 4), "f32"], rows: Tensor[(), "i64", "umat"]):
        window = tf.slice(x, (0, 0), sizes=(rows, 4), strides=(1, 1))
        result = tf.repeat_interleave(window, repeats=2, axis=0)
        return result


@module(entry="run", target=cpu.Target())
class SplitOtherAxis:
    gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))

    @func
    def run(x: Tensor[(4, 8), "f32", (4 @ gpu.g, 8)]):
        with Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            result = tf.repeat_interleave(placed, repeats=2, axis=1)
            return tf.reshard(result, layout=(4, 16))


@module(entry="run", target=cpu.Target())
class SplitBlocks:
    gpu = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))

    @func
    def run(x: Tensor[(8,), "f32", (4 @ gpu.g, 2)]):
        with Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)) as gpu:
            zero = tf.bitcast(tf.full_like(gpu.g, value=0), Layout(()))
            placed = x + tf.cast(zero, dtype="f32")
            result = tf.repeat_interleave(placed, repeats=2, axis=0)
            return tf.reshard(result, layout=(16,))


@module(entry="run", target=cpu.Target())
class PartialSum:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        with Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)) as gpu:
            contribution = x * tf.cast(gpu.g == 0, dtype="f32")
            placed = tf.bitcast(contribution, (4, 8) @ {gpu.g @ P("sum")})
            result = tf.repeat_interleave(placed, repeats=2, axis=1)
            return tf.reshard(result, layout=(4, 16))


@module(entry="run", target=cpu.Target())
class RepeatColumnsReference:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return tf.reshape(tf.stack((x, x), axis=2), new_shape=(4, 16))


@module(entry="run", target=cpu.Target())
class RepeatVectorReference:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return tf.reshape(tf.stack((x, x), axis=1), new_shape=(16,))
