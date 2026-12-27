"""Concat and stack inputs written as a list, a tuple, and a static comprehension."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="from_list", target=cpu.Target())
class ConcatFromList:
    @func
    def from_list(a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.concat([a, b], axis=0)


@module(entry="from_tuple", target=cpu.Target())
class ConcatFromTuple:
    @func
    def from_tuple(a: Tensor[(1, 4), "f32"], b: Tensor[(1, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.concat((a, b), axis=0)


@module(entry="stack_rows", target=cpu.Target())
class StackRows:
    @func
    def stack_rows(a: Tensor[(4,), "f32"], b: Tensor[(4,), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.stack([a, b], axis=0)


@module(entry="rows", target=cpu.Target())
class ComprehensionRows:
    @func
    def rows(x: Tensor[(2, 4), "f32"]) -> Tensor[(2, 4), "f32"]:
        return tf.stack([x[index, :] for index in range(2)], axis=0)

# RUN: roundtrip %s:ConcatFromList | filecheck %s --check-prefix=CHECK0
# CHECK0: @module(entry="from_list", target=cpu.Target())
# CHECK0: class ConcatFromList:
# CHECK0: @func
# CHECK0: def from_list(
# CHECK0: a: Tensor[(1, 4), "f32"],
# CHECK0: b: Tensor[(1, 4), "f32"]
# CHECK0: ) -> Tensor[(2, 4), "f32"]:
# CHECK0: v0 = tf.concat((a, b), axis=0)
# CHECK0: return v0
# RUN: roundtrip %s:ConcatFromTuple | filecheck %s --check-prefix=CHECK1
# CHECK1: @module(entry="from_tuple", target=cpu.Target())
# CHECK1: class ConcatFromTuple:
# CHECK1: @func
# CHECK1: def from_tuple(
# CHECK1: a: Tensor[(1, 4), "f32"],
# CHECK1: b: Tensor[(1, 4), "f32"]
# CHECK1: ) -> Tensor[(2, 4), "f32"]:
# CHECK1: v0 = tf.concat((a, b), axis=0)
# CHECK1: return v0
# RUN: roundtrip %s:StackRows | filecheck %s --check-prefix=CHECK2
# CHECK2: @module(entry="stack_rows", target=cpu.Target())
# CHECK2: class StackRows:
# CHECK2: @func
# CHECK2: def stack_rows(
# CHECK2: a: Tensor[(4,), "f32"],
# CHECK2: b: Tensor[(4,), "f32"]
# CHECK2: ) -> Tensor[(2, 4), "f32"]:
# CHECK2: v0 = tf.stack((a, b), axis=0)
# CHECK2: return v0
# RUN: roundtrip %s:ComprehensionRows | filecheck %s --check-prefix=CHECK3
# CHECK3: @module(entry="rows", target=cpu.Target())
# CHECK3: class ComprehensionRows:
# CHECK3: @func
# CHECK3: def rows(
# CHECK3: x: Tensor[(2, 4), "f32"]
# CHECK3: ) -> Tensor[(2, 4), "f32"]:
# CHECK3: v0 = 0
# CHECK3: v1 = 0
# CHECK3: v3 = x[0:1, :]
# CHECK3: v4 = tf.reshape(v3, new_shape=(4,))
# CHECK3: v5 = 1
# CHECK3: v6 = 0
# CHECK3: v8 = x[1:2, :]
# CHECK3: v9 = tf.reshape(v8, new_shape=(4,))
# CHECK3: v10 = tf.stack((v4, v9), axis=0)
# CHECK3: return v10
