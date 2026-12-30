# RUN: not as_script %s:ForgedEnvelope 2>&1 | filecheck %s --check-prefix=FORGED
# RUN: not as_script %s:UnknownDim 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not as_script %s:ReturnOnlyDim 2>&1 | filecheck %s --check-prefix=RET-ONLY
# RUN: not as_script %s:InconsistentParams 2>&1 | filecheck %s --check-prefix=BOUNDS
# RUN: not as_script %s:InconsistentReturn 2>&1 | filecheck %s --check-prefix=BOUNDS
# RUN: not as_script %s:InconsistentTupleReturn 2>&1 | filecheck %s --check-prefix=BOUNDS
# RUN: roundtrip %s:SingletonInterval
# RUN: not as_script %s:OverlappingIntervals 2>&1 | filecheck %s --check-prefix=OVERLAP
# RUN: not as_script %s:GapBetweenIntervals 2>&1 | filecheck %s --check-prefix=GAP

# FORGED: not contained in DimVar envelope [1, 7]
# UNKNOWN: specialization pattern.Range('OTHER', 1, 3) references unknown DimVar
# RET-ONLY: specialization pattern.Range('R_ret_only', 1, 3) references unknown DimVar
# BOUNDS: inconsistent DimVar bounds for 'S_inc' within function signature: [1, 7] vs [4, 15]
# OVERLAP: variant ranges do not partition envelope [1, 7] — gap or overlap at 4 (expected 6)
# GAP: variant ranges do not partition envelope [1, 7] — gap or overlap at 5 (expected 4)

"""Specializations partition the DimVar envelope declared by the signature."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_S = DimVar("S_env", 1, 7)
_R = DimVar("R_ret_only", 1, 7)
_LO = DimVar("S_inc", 1, 7)
_HI = DimVar("S_inc", 4, 15)


@module(entry="run", target=cpu.Target())
class ForgedEnvelope:
    @func
    def run(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        pass

    @run.specialize(pattern.Range("S_env", 0, 99))
    def forged(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x


@module(entry="run", target=cpu.Target())
class UnknownDim:
    @func
    def run(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        pass

    @run.specialize(pattern.Range("OTHER", 1, 3))
    def unknown(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x


@module(entry="run", target=cpu.Target())
class ReturnOnlyDim:
    @func
    def run() -> Tensor[(_R,), "f32"]:
        pass

    @run.specialize(pattern.Range("R_ret_only", 1, 3))
    def only_in_return() -> Tensor[(_R,), "f32"]:
        return tf.zeros(Tensor[(_R,), "f32"])


@module(entry="run", target=cpu.Target())
class InconsistentParams:
    @func
    def run(x: Tensor[(_LO,), "f32"], y: Tensor[(_HI,), "f32"]):
        return x


@module(entry="run", target=cpu.Target())
class InconsistentReturn:
    @func
    def run(x: Tensor[(_LO,), "f32"]) -> Tensor[(_HI,), "f32"]:
        return tf.zeros(Tensor[(_HI,), "f32"])


@module(entry="run", target=cpu.Target())
class InconsistentTupleReturn:
    @func
    def run(x: Tensor[(_LO,), "f32"]) -> Tuple[Tensor[(_HI,), "f32"], Tensor[(_HI,), "f32"]]:
        y = tf.zeros(Tensor[(_HI,), "f32"])
        return y, y


@module(entry="run", target=cpu.Target())
class SingletonInterval:
    @func
    def run(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        pass

    @run.specialize(pattern.Range("S_env", 1, 3))
    def below(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x

    @run.specialize(pattern.Range("S_env", 4, 4))
    def single(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x

    @run.specialize(pattern.Range("S_env", 5, 7))
    def above(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x


@module(entry="run", target=cpu.Target())
class OverlappingIntervals:
    @func
    def run(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        pass

    @run.specialize(pattern.Range("S_env", 1, 5))
    def below(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x

    @run.specialize(pattern.Range("S_env", 4, 7))
    def above(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x


@module(entry="run", target=cpu.Target())
class GapBetweenIntervals:
    @func
    def run(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        pass

    @run.specialize(pattern.Range("S_env", 1, 3))
    def below(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x

    @run.specialize(pattern.Range("S_env", 5, 7))
    def above(x: Tensor[(_S,), "f32"]) -> Tensor[(_S,), "f32"]:
        return x
