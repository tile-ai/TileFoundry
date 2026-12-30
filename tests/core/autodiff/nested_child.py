# RUN: roundtrip %s:Stack
# RUN: not tilefoundry autodiff %s:Stack --wrt x --recompute Stack.blocks.0.inner:h 2>&1 | filecheck %s --check-prefix=REFUSED23
# RUN: not tilefoundry autodiff %s:Stack --wrt x --recompute Block.inner:h 2>&1 | filecheck %s --check-prefix=REFUSED24

# REFUSED23: {{^}}tilefoundry: error: {{.*}}an element path has one child slot

# REFUSED24: {{^}}tilefoundry: error: {{.*}}an element path starts at the root Module 'Stack'
"""Each element of a ModuleList calls a child slot of its own: a path through two slots."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward")
class Layer:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        h = tf.matmul(x, w)
        return h * tf.exp(-h)


@module(entry="forward")
class Block:
    inner = Layer

    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        return inner(x, w)


@module(entry="forward", target=cpu.Target())
class Stack:
    blocks = ModuleList(Block, 2)

    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        return blocks[1](blocks[0](x, w), w)
