# RUN: roundtrip %s:SplitOneAxisTwice
# RUN: tilefoundry analyze %s:SplitOneAxisTwice | filecheck %s --check-prefix=ONE
# RUN: tilefoundry analyze %s:SplitTwoAxes | filecheck %s --check-prefix=TWO
# RUN: tilefoundry analyze %s:PartialOnOneAxis | filecheck %s --check-prefix=PARTIAL
# RUN: tilefoundry analyze %s:BroadcastAcrossCtas | filecheck %s --check-prefix=CTA

# ONE: result = tf.add(x, y)  # Tensor[(4, 8), "f32", ShardLayout( layout=Layout((2, 2, 8), (16, 8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology("gpu", 4),), layout=(2, 2), names=("a", "b")), )]{{$}}
# ONE-NEXT: return result
# TWO: result = tf.add(x, y)  # Tensor[(8, 8), "f32", ShardLayout( layout=Layout((2, 4, 2, 4), (32, 8, 4, 1)), attrs=(S(0), S(2)), mesh=Mesh((Topology("gpu", 4),), layout=(2, 2), names=("a", "b")), )]{{$}}
# TWO-NEXT: return result
# PARTIAL: result = tf.neg(x)  # Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(P("sum"), B()), mesh=Mesh((Topology("gpu", 4),), layout=(2, 2), names=("a", "b")), )]{{$}}
# PARTIAL-NEXT: return result
# CTA: result = tf.mul(rows, gamma)  # Tensor[(2, 16), "f32", ShardLayout( layout=Layout((2, 16), (16, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology("cta", 2), Topology("thread", 4)), layout=(2, 4), names=("tile", "y")), )]{{$}}
# CTA-NEXT: return result

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_GPU = Mesh((Topology("gpu", 4),), layout=(2, 2), names=("a", "b"))
_TARGET = cpu.Target()
_MATRIX = Layout((4, 8), (8, 1))
_SQUARE = Layout((8, 8), (8, 1))

_CTA_MESH = Mesh((Topology("cta", 2), Topology("thread", 4)), layout=(2, 4), names=("tile", "y"))


@module(entry="run", target=_TARGET)
class SplitOneAxisTwice:
    @func
    def run(
        x: Tensor[(4, 8), "f32", ShardLayout(_MATRIX, (S(0), B()), _GPU)],
        y: Tensor[(4, 8), "f32", ShardLayout(_MATRIX, (B(), S(0)), _GPU)],
    ):
        result = x + y
        return result


@module(entry="run", target=_TARGET)
class SplitTwoAxes:
    @func
    def run(
        x: Tensor[(8, 8), "f32", ShardLayout(_SQUARE, (S(0), B()), _GPU)],
        y: Tensor[(8, 8), "f32", ShardLayout(_SQUARE, (B(), S(1)), _GPU)],
    ):
        result = x + y
        return result


@module(entry="run", target=_TARGET)
class PartialOnOneAxis:
    @func
    def run(x: Tensor[(4, 8), "f32", ShardLayout(_MATRIX, (P("sum"), B()), _GPU)]):
        result = tf.neg(x)
        return result


@module(entry="run", target=_TARGET)
class BroadcastAcrossCtas:
    @func
    def run(
        rows: Tensor[(2, 16), "f32", ShardLayout(Layout((2, 16), (16, 1)), (S(0), S(1)), _CTA_MESH)],
        gamma: Tensor[(1, 16), "f32", ShardLayout(Layout((1, 16), (16, 1)), (B(), S(1)), _CTA_MESH)],
    ):
        result = rows * gamma
        return result
