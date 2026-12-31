# RUN: roundtrip %s:Looped
# RUN: tilefoundry schedule finalize %s:Looped %t.Looped.py
# RUN: filecheck %s --input-file %t.Looped.py --check-prefix=LOOPED
# RUN: image_sha256 %t.Looped.py | filecheck %s --check-prefix=IMAGE
# RUN: tilefoundry schedule finalize %s:Nested %t.Nested.py
# RUN: filecheck %s --input-file %t.Nested.py --check-prefix=NESTED
# RUN: image_sha256 %t.Nested.py | filecheck %s --check-prefix=IMAGE
# RUN: tilefoundry schedule finalize %s:Caller %t.caller.py
# RUN: filecheck %s --input-file %t.caller.py --check-prefix=CALL
# RUN: not image_sha256 %t.caller.py 2>&1 | filecheck %s --check-prefix=REFUSED

# LOOPED: for start in range(0, 128, 16):
# NESTED: for block in range(0, 2, 1):
# NESTED-NEXT: {{ *}}for offset in range(0, 64, 16):
# IMAGE: d9b733a63f17f3ff0304f7dfa348b25c2110cd174ec4295e254b36985575ee97
# CALL: tiles = Looped
# CALL: tiles(x, out)
# REFUSED: ValueError: {{.*}}H14 task descriptor cannot call 'tiles'

"""A statically tiled H14 schedule emits the same descriptors as its straight-line form."""

from tilefoundry.dsl import Layout, Mesh, ModuleList, T, Tensor, Topology, func, module, tf
from tilefoundry_apple import ane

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


@module(entry="forward", target=ane.Target("apple.m2_pro.ane"), topologies=(Topology("engine", 1),))
class Caller:
    tiles = ModuleList(Looped)

    @func
    def forward(x: Surface):
        return tiles(x)
