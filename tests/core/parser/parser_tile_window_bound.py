"""A tile loop window used as an explicit slice bound."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="stage", target=cpu.Target())
class TileWindowBound:
    @func
    def stage(x: Tensor[(1, 256, 64), "f32"]):
        out = x[:, 0:128, :]
        for t in tf.tile(128, 128):
            out = x[:, t : t + 128, :]
        return out

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: a tile loop variable is already a window and cannot be used as a slice bound; use x[:, t, :] or bind base = t + 0 before slicing (role 'subscript_index') at {{.*}}/parser_tile_window_bound.py:[[# @LINE - 4]]:24
