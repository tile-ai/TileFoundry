# RUN: roundtrip %s:ExplicitSharding
# RUN: tilefoundry analyze %s:ExplicitSharding | filecheck %s --check-prefix=EXPLICIT
# RUN: tilefoundry analyze %s:BroadcastFormal | filecheck %s --check-prefix=BROADCAST
# RUN: tilefoundry analyze %s:SymbolicSignature --dim call_seq=13 | filecheck %s --check-prefix=SYMBOLIC
# RUN: tilefoundry analyze %s:PartialTupleReturn | filecheck %s --check-prefix=PARTIAL
# RUN: tilefoundry analyze %s:CarryUsesArgumentLayout | filecheck %s --check-prefix=CARRY
# RUN: tilefoundry analyze %s:CarryKeepsEntryStorage | filecheck %s --check-prefix=ENTRY
# RUN: tilefoundry analyze %s:ZeroTripKeepsEntryStorage | filecheck %s --check-prefix=ENTRY
# RUN: not as_script %s:ShardedFormalRejectsPlain 2>&1 | filecheck %s --check-prefix=BIND
# RUN: not as_script %s:ShardedFormalRejectsOtherSplit 2>&1 | filecheck %s --check-prefix=MISMATCH
# RUN: not as_script %s:FormalRejectsShape 2>&1 | filecheck %s --check-prefix=MISMATCH
# RUN: not as_script %s:FormalRejectsDtype 2>&1 | filecheck %s --check-prefix=MISMATCH
# RUN: not as_script %s:CarryRejectsStorageChange 2>&1 | filecheck %s --check-prefix=YIELD
# RUN: not as_script %s:CarryRejectsDtypeChange 2>&1 | filecheck %s --check-prefix=YIELD
# RUN: not as_script %s:CarryRejectsShapeChange 2>&1 | filecheck %s --check-prefix=YIELD
# RUN: not as_script %s:CarryRejectsLayoutChange 2>&1 | filecheck %s --check-prefix=YIELD

# EXPLICIT: result = double(x)  # Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# BROADCAST: result = consume({{.*}})  # Tensor[(8, 16), "f32"]{{$}}
# SYMBOLIC: result = stage(x)  # Tensor[(26, 8), "f32"]{{$}}
# SYMBOLIC: def stage(
# SYMBOLIC: x: Tensor[(26, 8), "f32"]
# PARTIAL: result = partial_pair(x)  # Tuple[Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(B(), P("max")), mesh=Mesh((Topology("gpu", 8),), layout=(2, 4), names=("a", "b")), )], Tensor[(4, 8), "f32", ShardLayout( layout=Layout((4, 8), (8, 1)), attrs=(B(), P("max")), mesh=Mesh((Topology("gpu", 8),), layout=(2, 4), names=("a", "b")), )]]{{$}}
# CARRY: result = carry(x)  # Tensor[(8,), "f32", ShardLayout( layout=Layout((4, 2), (2, 1)), attrs=(S(0),), mesh=Mesh((Topology("gpu", 4),), layout=(4,), names=("g",)), )]{{$}}
# ENTRY: result = carry(x, y)  # Tensor[(8,), "f32", "umat"]{{$}}
# BIND: {{^}}VerifyError: {{.*}}type mismatch
# BIND: variable 'y'
# MISMATCH: {{^}}VerifyError: {{.*}}type mismatch
# YIELD: {{^}}VerifyError: {{.*}}LoopRegion yield 0 type mismatch for param 'acc'

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_GPU = Mesh((Topology("gpu", 4),), layout=(4,), names=("g",))
_SPLIT_ROWS = ShardLayout(Layout((4, 8)), (S(0),), _GPU)
_SPLIT_COLS = ShardLayout(Layout((4, 4, 2)), (S(1),), _GPU)
_OWNERS = Mesh((Topology("gpu", 8),), layout=(2, 4), names=("a", "b"))
_PARTIAL = ShardLayout(Layout((4, 8)), (B(), P("max")), _OWNERS)
_SEQ = DimVar("call_seq", 1, 4096)
_PACKED_BROADCAST = ShardLayout(Layout((4, 8, 16)), (B(),), _GPU)
_FORMAL_BROADCAST = ShardLayout(Layout((8, 16)), (B(),), _GPU)


@module(entry="run", target=cpu.Target())
class ExplicitSharding:
    @func
    def double(x: Tensor[(4, 8), "f32", _SPLIT_ROWS]):
        return x + x

    @func
    def run(x: Tensor[(4, 8), "f32", _SPLIT_ROWS]):
        result = double(x)
        return result


@module(entry="run", target=cpu.Target())
class ShardedFormalRejectsPlain:
    @func
    def double(x: Tensor[(4, 8), "f32", _SPLIT_ROWS]):
        return x + x

    @func
    def run(x_arg: Tensor[(4, 8), "f32"]):
        y = double(x_arg)
        return y


@module(entry="run", target=cpu.Target())
class ShardedFormalRejectsOtherSplit:
    @func
    def double(x: Tensor[(4, 8), "f32", _SPLIT_ROWS]):
        return x + x

    @func
    def run(x: Tensor[(4, 8), "f32", _SPLIT_COLS]):
        return double(x)


@module(entry="run", target=cpu.Target())
class BroadcastFormal:
    @func
    def consume(w: Tensor[(8, 16), "f32", _FORMAL_BROADCAST]):
        return w

    @func
    def run(packed: Tensor[(4, 8, 16), "f32", _PACKED_BROADCAST], layer: Tensor[(), "i64", "umat"]):
        sliced = tf.slice(packed, (layer, 0, 0), sizes=(1, 8, 16), strides=(1, 1, 1))
        result = consume(tf.reshape(sliced, new_shape=(8, 16)))
        return result


@module(entry="run", target=cpu.Target())
class SymbolicSignature:
    @func
    def stage(x: Tensor[(2 * _SEQ, 8), "f32"]):
        return x

    @func
    def run(x: Tensor[(_SEQ * 2, 8), "f32"]):
        result = stage(x)
        return result


@module(entry="run", target=cpu.Target())
class FormalRejectsShape:
    @func
    def double(x: Tensor[(4, 8), "f32"]):
        return x + x

    @func
    def run(x: Tensor[(4, 16), "f32"]):
        return double(x)


@module(entry="run", target=cpu.Target())
class FormalRejectsDtype:
    @func
    def double(x: Tensor[(4, 8), "f32"]):
        return x + x

    @func
    def run(x: Tensor[(4, 8), "bf16"]):
        return double(x)


@module(entry="run", target=cpu.Target())
class PartialTupleReturn:
    @func
    def partial_pair(x: Tensor[(4, 8), "f32"]):
        return x, x

    @func
    def run(x: Tensor[(4, 8), "f32", _PARTIAL]):
        result = partial_pair(x)
        return result


_SPLIT_VECTOR = ShardLayout(Layout((4, 2)), (S(0),), _GPU)
_BCAST_VECTOR = ShardLayout(Layout((8,)), (B(),), _GPU)


@module(entry="run", target=cpu.Target())
class CarryUsesArgumentLayout:
    @func
    def carry(x: Tensor[(8,), "f32"]):
        acc = x + x
        for i in range(8):
            acc = acc + x
        return acc

    @func
    def run(x: Tensor[(8,), "f32", _SPLIT_VECTOR]):
        result = carry(x)
        return result


@module(entry="run", target=cpu.Target())
class CarryKeepsEntryStorage:
    @func
    def carry(x: Tensor[(8,), "f32", "umat"], y: Tensor[(8,), "f32", "rmem"]):
        acc = x + x
        for i in range(8):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32", "umat"], y: Tensor[(8,), "f32", "rmem"]):
        result = carry(x, y)
        return result


@module(entry="run", target=cpu.Target())
class ZeroTripKeepsEntryStorage:
    @func
    def carry(x: Tensor[(8,), "f32", "umat"], y: Tensor[(8,), "f32", "rmem"]):
        acc = x + x
        for i in range(0):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32", "umat"], y: Tensor[(8,), "f32", "rmem"]):
        result = carry(x, y)
        return result


@module(entry="run", target=cpu.Target())
class CarryRejectsStorageChange:
    @func
    def carry(x: Tensor[(8,), "f32", "rmem"], y: Tensor[(8,), "f32", "smem"]):
        acc = x + x
        for i in range(8):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32", "rmem"], y: Tensor[(8,), "f32", "smem"]):
        return carry(x, y)


@module(entry="run", target=cpu.Target())
class CarryRejectsDtypeChange:
    @func
    def carry(x: Tensor[(8,), "f32"], y: Tensor[(8,), "f16"]):
        acc = x + x
        for i in range(8):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32"], y: Tensor[(8,), "f16"]):
        return carry(x, y)


@module(entry="run", target=cpu.Target())
class CarryRejectsShapeChange:
    @func
    def carry(x: Tensor[(8,), "f32"], y: Tensor[(4,), "f32"]):
        acc = x + x
        for i in range(8):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32"], y: Tensor[(4,), "f32"]):
        return carry(x, y)


@module(entry="run", target=cpu.Target())
class CarryRejectsLayoutChange:
    @func
    def carry(x: Tensor[(8,), "f32", _SPLIT_VECTOR], y: Tensor[(8,), "f32", _BCAST_VECTOR]):
        acc = x + x
        for i in range(8):
            acc = y
        return acc

    @func
    def run(x: Tensor[(8,), "f32", _SPLIT_VECTOR], y: Tensor[(8,), "f32", _BCAST_VECTOR]):
        return carry(x, y)
