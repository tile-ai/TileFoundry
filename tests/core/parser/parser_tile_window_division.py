"""A tile loop window divided with true division."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="stage", target=cpu.Target())
class TileWindowDivision:
    @func
    def stage(x: Tensor[(1, 256, 64), "f32"]):
        out = x[:, 0:64, :]
        for t in tf.tile(128, 128):
            out = x[:, t / 2, :]
        return out

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: tile windows only support ± c and * c (role 'subscript_index') at {{.*}}/parser_tile_window_division.py:[[# @LINE - 4]]:24
