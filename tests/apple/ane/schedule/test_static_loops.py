"""A statically tiled H14 schedule emits the same descriptors as its straight-line form."""

import pytest

from tilefoundry import analysis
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


def image(program):
    checked = analysis.check_program(program, program.entry_function())
    fn = finalize(analysis.analyze(*checked, analysis="memory")).entry_function()
    return ane_codegen.function_image(fn).to_bytes()


def test_strided_loop_matches_unrolled_image():
    assert image(Looped) == image(Expanded)
    assert any(isinstance(node, core.LoopRegion) for node in core.collect_exprs(Looped.entry_function().body))


@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Caller:
    tiles = ModuleList(Looped)

    @func
    def forward(x: Surface):
        return tiles(x)


def test_static_expansion_retains_submodule_call():
    checked = analysis.check_program(Caller, Caller.entry_function())
    lowered = finalize(analysis.analyze(*checked, analysis="memory"))
    assert "tiles" in lowered.children
    with pytest.raises(ValueError, match="H14 task descriptor cannot call 'tiles'"):
        ane_codegen.function_image(lowered.entry_function())
