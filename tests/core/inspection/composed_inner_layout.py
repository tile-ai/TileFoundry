# RUN: roundtrip %s:OffsetZero
# RUN: roundtrip %s:OffsetEight
# RUN: roundtrip %s:StridedOuter

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target())
class OffsetZero:
    @func
    def run(source: Tensor[(1, 8), "f32", ComposedLayout(Layout((1, 8), (8, 1)), 0, Layout((1, 8)))]):
        return source


@module(entry="run", target=cpu.Target())
class OffsetEight:
    @func
    def run(source: Tensor[(1, 8), "f32", ComposedLayout(Layout((1, 8), (8, 1)), 8, Layout((1, 8)))]):
        return source


@module(entry="run", target=cpu.Target())
class StridedOuter:
    @func
    def run(source: Tensor[(1, 8), "f32", ComposedLayout(Layout((1, 8), (8, 1)), 0, Layout((1, 8), (0, 2)))]):
        return source
