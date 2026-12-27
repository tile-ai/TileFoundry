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
# CHECK0: tf.concat((a, b), axis=0)
# RUN: roundtrip %s:ConcatFromTuple | filecheck %s --check-prefix=CHECK1
# CHECK1: tf.concat((a, b), axis=0)
# RUN: roundtrip %s:StackRows | filecheck %s --check-prefix=CHECK2
# CHECK2: tf.stack((a, b), axis=0)
# RUN: roundtrip %s:ComprehensionRows | filecheck %s --check-prefix=CHECK3
# CHECK3: [[ROW0:v[0-9]+]] = x[0:1, :]
# CHECK3: [[FLAT0:v[0-9]+]] = tf.reshape([[ROW0]], new_shape=(4,))
# CHECK3: [[ROW1:v[0-9]+]] = x[1:2, :]
# CHECK3: [[FLAT1:v[0-9]+]] = tf.reshape([[ROW1]], new_shape=(4,))
# CHECK3: tf.stack(([[FLAT0]], [[FLAT1]]), axis=0)
