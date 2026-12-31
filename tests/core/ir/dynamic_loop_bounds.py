# RUN: roundtrip %s:SumOfFive
# RUN: evaluate %s:SumOfFive %s:DynamicExtent --rtol 1e-5 --atol 1e-8
# RUN: evaluate %s:SumTwoOfEight %s:DynamicCeilDiv
# RUN: evaluate %s:SumThreeOfTen %s:DynamicCeilDiv
# RUN: evaluate %s:SumEvenPositions %s:DynamicStep --rtol 1e-5 --atol 1e-8
# RUN: not evaluate %s:SumOfFive %s:UnboundExtent 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: not evaluate %s:SumOfFive %s:NegativeExtent 2>&1 | filecheck %s --check-prefix=NEGATIVE
# RUN: not evaluate %s:ZeroStep %s:DynamicStep 2>&1 | filecheck %s --check-prefix=ZERO

# UNBOUND: {{^}}EvalError: evaluator: LoopRegion extent: resolve_dim: unbound DimVar 'not_a_param_dim'
# NEGATIVE: {{^}}EvalError: evaluator: LoopRegion extent must be non-negative, got -95
# ZERO: {{^}}EvalError: evaluator: LoopRegion step must be positive, got 0

"""Draw concrete arguments from the first signature of each pair.

The second function must resolve its loop bounds from those argument shapes
at evaluation time. Specializing it before evaluation would erase the DimVars.
"""

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_N = DimVar("seq_len", 1, 99)
_B = DimVar("blk", 0, 15)
_FREE = DimVar("not_a_param_dim", 1, 99)


@module(entry="run", target=cpu.Target())
class SumOfFive:
    @func
    def run(x: Tensor[(5,), "f32"]):
        return tf.reduce(x, axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=cpu.Target())
class SumEvenPositions:
    @func
    def run(x: Tensor[(8,), "f32"], stride_hint: Tensor[(2,), "f32"]):
        return tf.reduce(x[::2], axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=cpu.Target())
class ZeroStep:
    @func
    def run(x: Tensor[(5,), "f32"], stride_hint: Tensor[(0,), "f32"]):
        return tf.reduce(x, axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="sumloop", target=cpu.Target())
class DynamicExtent:
    @func
    def sumloop(x: Tensor[(_N,), "f32"]):
        acc = tf.zeros(Tensor[(), "f32"])
        for i in range(_N):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc


@module(entry="sumloop", target=cpu.Target())
class DynamicStep:
    @func
    def sumloop(x: Tensor[(_N,), "f32"], stride_hint: Tensor[(_B,), "f32"]):
        acc = tf.zeros(Tensor[(), "f32"])
        for i in range(0, _N, _B):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc


@module(entry="sumloop", target=cpu.Target())
class UnboundExtent:
    @func
    def sumloop(x: Tensor[(_N,), "f32"]):
        acc = tf.zeros(Tensor[(), "f32"])
        for i in range(_FREE):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc


@module(entry="sumloop", target=cpu.Target())
class NegativeExtent:
    @func
    def sumloop(x: Tensor[(_N,), "f32"]):
        acc = tf.zeros(Tensor[(), "f32"])
        for i in range(_N - 100):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc


@module(entry="run", target=cpu.Target())
class SumTwoOfEight:
    @func
    def run(x: Tensor[(8,), "f32"]):
        return tf.reduce(x[:2], axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=cpu.Target())
class SumThreeOfTen:
    @func
    def run(x: Tensor[(10,), "f32"]):
        return tf.reduce(x[:3], axes=(0,), keepdim=False, kind=ReduceKind.SUM)


@module(entry="run", target=cpu.Target())
class DynamicCeilDiv:
    @func
    def run(x: Tensor[(_N,), "f32"]):
        acc = tf.zeros(Tensor[(), "f32"])
        for i in range(ceildiv(_N, 4)):
            selected = tf.index_select(x, tf.reshape(i, new_shape=(1,)), dim=0)
            acc = acc + tf.reshape(selected, new_shape=())
        return acc
