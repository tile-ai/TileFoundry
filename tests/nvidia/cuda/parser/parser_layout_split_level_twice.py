from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(
    entry="f",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", 128),),
)
class Model:
    @func
    def f(x: Tensor[(4, 64), "f32"]):
        with Mesh(("cta",), layout=(4, 32), names=("x", "y")) as first:
            with Mesh(("cta",), layout=(2, 64), names=("p", "q")) as second:
                return tf.reshard(
                    x,
                    (4 @ first.x, 64 @ second.q),
                    "gmem",
                )

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: a layout can split one topology once; two of these meshes name ['cta'] (role 'layout') at {{.*}}/parser_layout_split_level_twice.py:[[# @LINE - 5]]:21
