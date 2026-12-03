"""A statically tiled H14 schedule emits the same descriptors as its straight-line form."""

import pytest

from tests.core._corpus import reload
from tilefoundry import analysis, inspection
from tilefoundry.dsl import Layout, Mesh, ModuleList, T, Tensor, Topology, func, module, tf
from tilefoundry.ir import core
from tilefoundry.schedule import finalize
from tilefoundry_apple import ane
from tilefoundry_apple.ane.codegen import module as ane_codegen

from ..fixtures.scheduled.unary_tiled import Program as Expanded

Shape = (1, 64, 128, 128)
TileShape = (1, 64, 16, 128)
Surface = Tensor[Shape, "f16", Layout(Shape, (1048576, 16384, 128, 1)), "gmem"]
Local = Tensor[TileShape, "f16", Layout(TileShape, (131072, 2048, 128, 1)), "smem"]
Stored = Tensor[TileShape, "f16", Layout(TileShape, (1048576, 16384, 128, 1)), "gmem"]


@module(entry="unary_tiled", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Looped:
    @func
    def unary_tiled(x: Surface):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            out = tf.empty(Surface)
            for start in range(0, 128, 16):
                xs = tf.schedule((x[:, :, start : start + 16, :], tf.empty(Local)), op=T.ane.load())
                ys = tf.schedule((xs, tf.empty(Local)), op=T.ane.unary(bias=1.0))
                tile = tf.schedule((ys, tf.empty(Stored)), op=T.ane.store())
                out = tf.insert_slice(out, tile, (0, 0, start, 0))
            return out


@module(entry="unary_tiled", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Nested:
    @func
    def unary_tiled(x: Surface):
        with Mesh(("engine",), layout=(1,), names=("engine",)):
            out = tf.empty(Surface)
            for block in range(2):
                for offset in range(0, 64, 16):
                    start = block * 64 + offset
                    xs = tf.schedule((x[:, :, start : start + 16, :], tf.empty(Local)), op=T.ane.load())
                    ys = tf.schedule((xs, tf.empty(Local)), op=T.ane.unary(bias=1.0))
                    tile = tf.schedule((ys, tf.empty(Stored)), op=T.ane.store())
                    out = tf.insert_slice(out, tile, (0, 0, start, 0))
            return out


def lower(program):
    checked = analysis.check_program(program, program.entry_function())
    return finalize(analysis.analyze(*checked, analysis="memory"))


@pytest.mark.parametrize("program", (Looped, Nested), ids=("strided", "nested"))
def test_strided_loop_matches_unrolled_image(program):
    lowered = lower(program)
    assert any(isinstance(stmt, core.For) for stmt in lowered.entry_function().body[0].body)
    reloaded = reload(inspection.as_script(lowered), lowered.name)
    actual = ane_codegen.function_image(reloaded.entry_function()).to_bytes()
    assert actual == ane_codegen.function_image(lower(Expanded).entry_function()).to_bytes()


@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Caller:
    tiles = ModuleList(Looped)

    @func
    def forward(x: Surface):
        return tiles(x)


def test_loop_lowering_retains_submodule_call():
    lowered = lower(Caller)
    assert "tiles" in lowered.children
    with pytest.raises(ValueError, match="H14 task descriptor cannot call 'tiles'"):
        ane_codegen.function_image(lowered.entry_function())
