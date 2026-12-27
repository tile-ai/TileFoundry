"""Parser-owned checks for canonical grid-loop bindings."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, reload, special
from tilefoundry import inspection
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, types
from tilefoundry.ir import utils as ir_utils
from tilefoundry.ir.hir import math, sharding

FIXTURES = Path(__file__).parents[1] / "fixtures"
GQA_DECODE = FIXTURES / "placed" / "gqa_decode.py"
SIGNED_LITERALS = FIXTURES / "parser" / "signed_literals.py"
SLICE_LAYOUTS = FIXTURES / "parser" / "slice_layouts.py"


class RoundtripCase(Case):
    """A parsed program checked by the IR it builds or the script it prints."""


@case
class GqaCorrectionReadsOldCarryAndUniqueYield(RoundtripCase):
    path: Path = GQA_DECODE

    def guard(self, state, problems):
        entry = state.entry_function()
        function = valuation.InstantiateDimensionCloner({"ctx_len": 8}).function(entry)
        printed = inspection.as_script(function)

        assert printed.count("        m_new = tf.max(m, score)") == 1
        assert " = tf.sub(m, m_new)" in printed
        lines = printed.splitlines()
        start = next(
            index for index, line in enumerate(lines) if line.lstrip() == "for i in range(8):"
        )
        loop_indent = lines[start][: -len(lines[start].lstrip())]
        body_indent = loop_indent + "    "
        end = next(
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith(loop_indent) and not lines[index].startswith(body_indent)
        )
        yielded = lines[end - 3 : end]
        assert [line.split(" = ", 1)[0] for line in yielded] == [
            f"{body_indent}l",
            f"{body_indent}o",
            f"{body_indent}m",
        ]
        assert yielded[-1] == f"{body_indent}m = m_new"
        assert len({line.split(" = ", 1)[1] for line in yielded}) == 3
        assert lines[end] == f'{loop_indent}k_n = tf.cast(k_new, dtype="f32")'


@dataclass(frozen=True)
class SignedLiteral(RoundtripCase):
    """A literal's sign belongs to its constant."""

    expected: float | int | None = None

    def guard(self, state, problems):
        result = state.entry_function().body
        assert isinstance(result, expr.Constant)
        assert type(result.value) is type(self.expected)
        assert result.value == self.expected


@case
class NegativeFloatLiteral(SignedLiteral):
    path: Path = SIGNED_LITERALS
    name: str | None = "NegativeFloatLiteral"
    expected: float | int | None = -1.0


@case
class NegativeIntegerLiteral(SignedLiteral):
    path: Path = SIGNED_LITERALS
    name: str | None = "NegativeIntegerLiteral"
    expected: float | int | None = -3


@case
class NegativeInfinityLiteral(SignedLiteral):
    path: Path = SIGNED_LITERALS
    name: str | None = "NegativeInfinityLiteral"
    expected: float | int | None = float("-inf")


@case
class NegatedValue(RoundtripCase):
    """Negating a runtime value remains a call."""

    path: Path = SIGNED_LITERALS
    name: str | None = "NegatedValue"

    def guard(self, state, problems):
        function = state.entry_function()
        result = function.body
        assert isinstance(result, expr.Call)
        assert isinstance(result.target, math.Unary)
        assert result.target.kind is expr.UnaryKind.NEG
        assert result.args[0] is function.params[0]


@case
class SliceLayouts(RoundtripCase):
    """A type on a slice prints as the slice it names and reparses to the same type."""

    path: Path = SLICE_LAYOUTS

    def guard(self, state, problems):
        printed = inspection.as_script(state)
        assert "ShardLayout(" not in printed
        for written in (
            '(4, 8) @ gpu[:1]]',
            '(4, 8) @ {gpu[:1].pp @ V()}]',
            '@ gpu[1:].cp',
            'layout=(4, 8) @ gpu[1:]',
            '((8, 8) | Swizzle(1, 2, 3)) @ gpu[1:]]',
        ):
            assert written in printed
        again = reload(printed, state.name)
        assert inspection.as_script(again) == printed
        assert [param.type for param in again.entry_function().params] == [
            param.type for param in state.entry_function().params
        ]


@case
class StatedStrideSplit(RoundtripCase):
    """A stated stride on a split axis spreads over the axis's factors.

    See [shard §7.1.1](docs/spec/shard.md#711-layoutshape).
    """

    path: Path = FIXTURES / "parser" / "stated_stride_split.py"

    def guard(self, state, problems):
        layout = state.entry_function().params[0].type.layout
        assert (layout.layout, layout.attrs) == (
            types.Layout((4, 8, 2), (16, 2, 1)),
            (types.Split(0), types.Split(1)),
        )


def _reshard_layouts(module) -> list:
    return [
        value.target.layout
        for value in core.collect_exprs(module.entry_function().body)
        if isinstance(value, expr.Call) and isinstance(value.target, sharding.Reshard)
    ]


@case
class SliceBroadcast(RoundtripCase):
    """A layout on a slice binding's own mesh prints in a form that reads back unchanged.

    See [inspection §2.3](docs/spec/inspection.md#23-dsl-text-forms).
    """

    path: Path = FIXTURES / "parser" / "slice_broadcast.py"

    def guard(self, state, problems):
        printed = inspection.as_script(state)
        again = reload(printed, state.name)
        assert inspection.as_script(again) == printed
        layouts = _reshard_layouts(state)
        assert len(layouts) == 1 and _reshard_layouts(again) == layouts


@case
class StatedStrideBroadcast(RoundtripCase):
    """Sugar with stated strides keeps the ``ShardLayout`` it writes, and prints as it loads.

    Default strides print too, as the bare shape would read as the plain layout, and a layout
    on the inner mesh alone prints in full.
    See [shard surface syntax sugar](docs/spec/shard.md#surface-syntax-sugar).
    """

    path: Path = FIXTURES / "parser" / "stated_stride_broadcast.py"

    def guard(self, state, problems):
        layouts = _reshard_layouts(state)
        assert all(isinstance(layout, types.ShardLayout) for layout in layouts)
        assert sorted((layout.layout.strides, len(layout.attrs)) for layout in layouts) == [
            ((1, 4), 2),
            ((8, 1), 1),
            ((8, 1), 2),
        ]
        assert _reshard_layouts(reload(inspection.as_script(state), state.name)) == layouts


@case
class BroadcastSubScope(RoundtripCase):
    """All-Broadcast layouts on part of the scope print in full, and one on all of it as sugar.

    The layout on every mesh loads back as itself. The other two are checked against the long
    form as it is: here it drops the ``cta`` topology, which they do not take part on, so they
    load back as what ``filter_topologies`` gives rather than on their own mesh.
    """

    path: Path = FIXTURES / "parser" / "broadcast_sub_scope.py"

    def guard(self, state, problems):
        layouts = _reshard_layouts(state)
        meshes = [[topology.name for topology in layout.mesh.topologies] for layout in layouts]
        assert sorted(zip((layout.layout.strides for layout in layouts), meshes)) == [
            ((1, 4), ["cta", "thread"]),
            ((1, 4), ["warp", "cta", "thread"]),
            ((8, 1), ["cta", "thread"]),
        ]
        printed = inspection.as_script(state)
        again = reload(printed, state.name)
        assert _reshard_layouts(again) == [
            layout if len(mesh) == 3 else ir_utils.filter_topologies(layout)
            for layout, mesh in zip(layouts, meshes)
        ]
        assert inspection.as_script(again) == printed


@case
class PaletteDTypes(RoundtripCase):
    path: Path = FIXTURES / "parser" / "palette_dtypes.py"

    def guard(self, state, problems):
        printed = inspection.as_script(state)
        again = reload(printed, state.name)
        assert inspection.as_script(again) == printed
        for param, width in zip(again.entry_function().params, (4, 6, 8), strict=True):
            dtype = param.type.dtype
            assert dtype is expr.DType.from_name(f"f16p{width}")
            assert isinstance(dtype, expr.PaletteDType)
            assert (dtype.bit_width, dtype.exponent_bits, dtype.mantissa_bits) == (width, 5, 10)
            assert dtype.value_dtype is expr.DType.f16


CASES = special(RoundtripCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_roundtrip_case(case: RoundtripCase) -> None:
    check_case(case)
