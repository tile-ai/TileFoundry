"""A ModuleList slot or a tuple field picked by a literal, and by arithmetic that comes to it."""

from typing import Tuple

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward")
class Layer:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        return tf.matmul(x, w)


@module(entry="forward", target=cpu.Target())
class SlotLiteral:
    layers = ModuleList(Layer, 3)

    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        return layers[1](x, w)


@module(entry="forward", target=cpu.Target())
class SlotArithmetic:
    layers = ModuleList(Layer, 3)

    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        return layers[0 + 1](x, w)


@module(entry="forward", target=cpu.Target())
class FieldLiteral:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tuple[Tensor[(3, 3), "f32"], Tensor[(3, 3), "f32"]]):
        return tf.matmul(x, w[1])


@module(entry="forward", target=cpu.Target())
class FieldArithmetic:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tuple[Tensor[(3, 3), "f32"], Tensor[(3, 3), "f32"]]):
        return tf.matmul(x, w[0 + 1])
