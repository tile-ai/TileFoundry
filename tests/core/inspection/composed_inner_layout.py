# RUN: roundtrip %s:OffsetZero | filecheck %s --check-prefix=OFFSETZERO
# RUN: roundtrip %s:OffsetEight | filecheck %s --check-prefix=OFFSETEIGHT
# RUN: roundtrip %s:StridedOuter | filecheck %s --check-prefix=STRIDEDOUTER

# OFFSETZERO: Layout((1, 8), (8, 1))
# OFFSETEIGHT: Layout((1, 8), (8, 1))
# STRIDEDOUTER: Layout((1, 8), (8, 1))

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
