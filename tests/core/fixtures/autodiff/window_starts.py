"""A window started at a literal, and at arithmetic that comes to it; ``Past`` runs off axis 0."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class InsideLiteral:
    @func
    def forward(x: Tensor[(4, 6), "f32"]):
        window = x[1:3, 2:5]
        return tf.reduce(window * window, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)


@module(entry="forward", target=cpu.Target())
class InsideArithmetic:
    @func
    def forward(x: Tensor[(4, 6), "f32"]):
        window = x[0 + 1 : 3, 2:5]
        return tf.reduce(window * window, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)


@module(entry="forward", target=cpu.Target())
class PastLiteral:
    @func
    def forward(x: Tensor[(4, 6), "f32"]):
        window = x[2:5, 2:5]
        return tf.reduce(window * window, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)


@module(entry="forward", target=cpu.Target())
class PastArithmetic:
    @func
    def forward(x: Tensor[(4, 6), "f32"]):
        window = x[1 + 1 : 5, 2:5]
        return tf.reduce(window * window, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)
