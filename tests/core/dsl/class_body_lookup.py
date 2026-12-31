# RUN: roundtrip %s:_Demo | filecheck %s --check-prefix=ORDER
# RUN: roundtrip %s:_Demo.leaf | filecheck %s --check-prefix=LOOKUP
# RUN: not as_script %s:_Demo.not_a_function 2>&1 | filecheck %s --check-prefix=UNKNOWN
# RUN: not tilefoundry check %s:_WithMethod.describe --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=METHOD
# RUN: not tilefoundry check %s:_MethodsOnly.walk --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=METHODS_ONLY
# RUN: not tilefoundry check %s:_NoStep --device cpu --inputs random --out output --fn nan_inf 2>&1 | filecheck %s --check-prefix=NO_STEP
# RUN: tilefoundry check %s:_NoStep.helper --device cpu --inputs random --out output --fn nan_inf | filecheck %s --check-prefix=STEP

# ORDER: @module(entry="composed", target=cpu.Target())
# ORDER: def leaf(
# ORDER: def double(
# ORDER: def composed(
# LOOKUP: @module(entry="leaf", target=cpu.Target())
# LOOKUP: def leaf(
# LOOKUP: def composed(
# LOOKUP: y = leaf(x, g)
# UNKNOWN: symbol 'not_a_function' must resolve to exactly one function, found 0
# METHOD: not orchestration method _WithMethod.describe; select one of its HIR functions instead: only
# METHODS_ONLY: not orchestration method _MethodsOnly.walk; select one of its HIR functions instead: none
# NO_STEP: Module '_NoStep' declares no entry, so it has no default step
# STEP: PASS

"""Class bodies that make a Module: functions, an orchestration method, methods alone."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="composed", target=cpu.Target())
class _Demo:
    @func
    def leaf(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

    @func
    def double(x: Tensor[(2, 4), "f32"]):
        return x + x

    @func
    def composed(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        y = leaf(x, g)
        return double(y)


@module(entry="only", target=cpu.Target())
class _WithMethod:
    @func
    def only(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)

    def describe(self):
        return f"{self.name}/{self.entry}"


@module(target=cpu.Target())
class _MethodsOnly:
    def walk(self, x):
        return x


@module(target=cpu.Target())
class _NoStep:
    @func
    def helper(x: Tensor[(2, 4), "f32"], g: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.rms_norm(x, g)
