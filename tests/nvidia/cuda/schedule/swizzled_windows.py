# RUN: roundtrip %s:RowsAndColumn
# RUN: tilefoundry schedule finalize %s:RowsAndColumn %t.rows.py
# RUN: filecheck %s --input-file %t.rows.py --check-prefix=ROWS
# RUN: tilefoundry schedule finalize %s:Rows %t.row.py
# RUN: filecheck %s --input-file %t.row.py --check-prefix=ROW
# RUN: tilefoundry schedule finalize %s:Columns %t.column.py
# RUN: filecheck %s --input-file %t.column.py --check-prefix=COLUMN
# ROWS: layout=((16, 16), (64, 1)) + 528 | Swizzle(2, 3, 3)
# ROW: layout=((16, 16), (64, 1)) + 1024 | Swizzle(3, 3, 3)
# COLUMN: layout=((16, 16), (64, 1)) + 16 | Swizzle(3, 3, 3)

"""Windows retain the complete base offset before applying shared-memory swizzling."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TARGET = cuda.Target("nvidia.h200_sxm")
_TOPS = (Topology("cta", 1), Topology("thread", 1))


def window(bits, row, column):
    layout = ComposedLayout(Swizzle(bits, 3, 3), 0, Layout((32, 64), (64, 1)))

    @module(entry="run", target=_TARGET, topologies=_TOPS)
    class Window:
        @func
        def run(x: Tensor[(32, 64), "bf16"]):
            with Mesh(("cta",), layout=(1,), names=("block",)) as _block:
                with Mesh(("thread",), layout=(1,), names=("lane",)) as _lane:
                    tile = tf.schedule((x, tf.empty(Tensor[(32, 64), "bf16", layout, "smem"])), op=T.copy())
                    selected = tile[row:row + 16, column:column + 16]
                    return tf.schedule((selected, tf.empty(Tensor[(16, 16), "bf16"])), op=T.copy())

    return Window


RowsAndColumn = window(2, 8, 16)
Rows = window(3, 16, 0)
Columns = window(3, 0, 16)
