"""Parser diagnostics and index readings for authored slices and subscripts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.core._corpus import reload
from tilefoundry import cli, inspection, parser, services, target
from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import sharding, tensor

DIAGNOSTICS = Path(__file__).parents[1] / "fixtures" / "diagnostics"


def test_tile_window_bound_rejected() -> None:
    with pytest.raises(
        parser.ParseError,
        match=r"tile loop variable is already a window.*x\[:, t, :\].*base = t \+ 0",
    ):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_tile_window_bound.py"))


def test_tile_window_rejects_division() -> None:
    with pytest.raises(parser.ParseError, match=r"tile windows only support ± c and \* c"):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_tile_window_division.py"))


def test_literal_index_rejects_division() -> None:
    with pytest.raises(parser.ParseError, match=r"index arithmetic uses //"):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_literal_index_division.py"))


def test_symbolic_index_rejects_division() -> None:
    with pytest.raises(parser.ParseError, match=r"index arithmetic uses //"):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_symbolic_index_division.py"))


def test_endpoint_rejects_a_zero_divisor() -> None:
    with pytest.raises(parser.ParseError, match=r"integer division or modulo by zero"):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_endpoint_zero_divisor.py"))


def test_endpoint_rejects_float_arithmetic() -> None:
    with pytest.raises(parser.ParseError, match=r"index arithmetic takes integers.*not float and int"):
        cli.load_authored_ir(str(DIAGNOSTICS / "parser_endpoint_float_arithmetic.py"))


ENDPOINT_VALUES = Path(__file__).parents[1] / "fixtures" / "parser" / "endpoint_values.py"


def _window(selection: str) -> expr.Call:
    return cli.load_authored_ir(f"{ENDPOINT_VALUES}:{selection}").lookup("hir").body


def _relations(call: expr.Call) -> tuple:
    ctx = typeinfer.TypeInferContext()
    typeinfer.TypeInferVisitor().visit(call, ctx)
    return tuple(access.relations_of(call, ctx))


@pytest.mark.parametrize("pair", ["Columns", "Rows", "Reversed", "Cancelled", "Divisor", "Modulus"])
def test_an_endpoint_written_as_arithmetic_slices_like_its_value(pair) -> None:
    """The start stays as written, and the Slice reads it as its value."""
    literal, arithmetic = (_window(f"{pair}{form}") for form in ("Literal", "Arithmetic"))
    pairs = tuple(zip(arithmetic.args[1].elements, literal.args[1].elements, strict=True))
    assert sum(isinstance(written, expr.Call) for written, _ in pairs) == 1
    for written, value in pairs:
        assert isinstance(value, expr.Constant)
        assert services.normalize_dim(written) == value.value
    for attribute in ("sizes", "strides"):
        assert getattr(arithmetic.target, attribute) == getattr(literal.target, attribute)
    assert arithmetic.type == literal.type
    for written, value in zip(_relations(arithmetic), _relations(literal), strict=True):
        assert written.values == value.values
        assert written.relation.is_equal(value.relation)


def test_a_start_beside_a_runtime_product_reads_back_as_written() -> None:
    """``2 * 2`` beside ``i * 2`` stays dimension arithmetic through a print and a reload.

    The window reads ``i`` once, as the one written ``4:8`` does. The runtime product reads back
    as arithmetic on scalar tensors on both sides (#467).
    """
    reread = {}
    for form in ("Literal", "Arithmetic"):
        module = cli.load_authored_ir(f"{ENDPOINT_VALUES}:ProductBeside{form}")
        reread[form] = reload(inspection.as_script(module), module.name).lookup("hir").body
    _, written = reread["Arithmetic"].args[1].elements
    assert expr.is_dim_op_call(written) and services.normalize_dim(written) == 4
    assert [len(stated.values) for stated in _relations(reread["Arithmetic"])] == [
        len(stated.values) for stated in _relations(reread["Literal"])
    ]


def test_a_tf_slice_start_written_as_a_tensor_sum_slices_like_a_runtime_start() -> None:
    """``8 + 8`` passed to ``tf.slice`` is not a window bound, so it is no static origin.

    The layout keeps offset 0, and the read of the base takes the start as one runtime value.
    """
    tensor_sum, runtime = (_window(f"Columns{form}") for form in ("TensorSum", "Runtime"))
    assert tensor_sum.type == runtime.type
    for call in (tensor_sum, runtime):
        assert [len(stated.values) for stated in _relations(call)] == [1, 0, 0]


@pytest.mark.parametrize(("offset", "aliased"), [(1024, 0), (0, None)])
def test_a_reshard_of_a_window_started_at_arithmetic_aliases_as_at_its_value(
    offset, aliased
) -> None:
    """Rows 16 to 31 of a plain base are a view where the result starts at them, else a copy."""
    rows = types.Layout((16, 64), (64, 1))
    placed = types.make_composed_layout(None, offset, rows) if offset else rows
    for form in ("Literal", "Arithmetic"):
        window = _window(f"PlainRows{form}")
        result = replace(window.type, layout=placed)
        reshard = expr.Call(
            sharding.Reshard(layout=placed, storage=result.storage), (window,), type=result
        )
        assert access.aliased_operand(reshard, target.StorageOwners()) == aliased


INDEX_VALUES = Path(__file__).parents[1] / "fixtures" / "parser" / "index_values.py"


@pytest.mark.parametrize("pair", ["Slot", "Field"])
def test_a_subscript_written_as_arithmetic_picks_like_its_value(pair) -> None:
    """``0 + 1`` picks the ModuleList slot or tuple field ``1`` picks."""
    literal, arithmetic = (
        inspection.as_script(cli.load_authored_ir(f"{INDEX_VALUES}:{pair}{form}")).replace(pair + form, "")
        for form in ("Literal", "Arithmetic")
    )
    assert arithmetic == literal


BOUND_STARTS = Path(__file__).parents[1] / "fixtures" / "parser" / "bound_starts.py"


def _windows(module: core.Module) -> list[expr.Call]:
    return [
        node
        for node in core.collect_exprs(module.entry_function().body)
        if isinstance(node, expr.Call) and isinstance(node.target, tensor.Slice)
    ]


def _start(start) -> object:
    """A start as its window reads it: a literal, dimension arithmetic and its value, or a kind."""
    if isinstance(start, expr.Constant):
        return start.value
    if expr.is_dim_op_call(start):
        value = services.normalize_dim(start)
        return "dim", value if isinstance(value, int) else "runtime"
    return type(start).__name__


@pytest.mark.parametrize(
    "name",
    [
        "SliceAndReturn",
        "NestedAndReturn",
        "TwoWindows",
        "ReadByBound",
        "ArithmeticDivisor",
        "TileBesideCeildiv",
    ],
)
def test_a_start_read_beyond_its_window_reads_back_by_its_binding(name) -> None:
    """The print reads back to itself, and each window starts and reads as it did before.

    A start stays dimension arithmetic with the value it had, and its window reads no more
    runtime values.
    """
    module = cli.load_authored_ir(f"{BOUND_STARTS}:{name}")
    printed = inspection.as_script(module)
    rebuilt = reload(printed, module.name)
    assert inspection.as_script(rebuilt) == printed
    for authored, reread in zip(_windows(module), _windows(rebuilt), strict=True):
        assert [_start(start) for start in reread.args[1].elements] == [
            _start(start) for start in authored.args[1].elements
        ]
        assert [len(stated.values) for stated in _relations(reread)] == [
            len(stated.values) for stated in _relations(authored)
        ]
