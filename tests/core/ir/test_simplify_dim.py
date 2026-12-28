"""Construction and IR-boundary normalization for dimension arithmetic."""

from __future__ import annotations

import copy
import operator

import pytest

from tilefoundry import services
from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import expr, types
from tilefoundry.ir.hir import math, tensor


def _i64(v: int) -> expr.Constant:
    return expr.Constant(type=types.TensorType.from_scalar(expr.DType.i64), value=v)


def test_simplify_dim_only_constructs_constant_arithmetic() -> None:
    table = [
        (expr.DimAdd, "add", 3, 4),
        (expr.DimSub, "sub", 10, 4),
        (expr.DimMul, "mul", 3, 4),
        (expr.DimFloorDiv, "floordiv", 17, 4),
        (expr.DimMod, "mod", 17, 5),
        (expr.DimMin, "min", 7, 3),
        (expr.DimMax, "max", 7, 3),
        (expr.DimFloorDiv, "floordiv", -7, 2),
    ]
    for op_cls, kind, a, b in table:
        result = services.simplify_dim(kind, (_i64(a), _i64(b)))
        assert isinstance(result, expr.Call)
        assert isinstance(result.target, op_cls)
        assert result.args == (_i64(a), _i64(b))
        assert result.type == types.TensorType.from_umat_scalar()


def test_simplify_dim_constructs_symbolic_and_invalid_arithmetic() -> None:
    sym = expr.DimVar("M", 1, 1023) - 1
    for kind, op_cls in (("add", expr.DimAdd), ("floordiv", expr.DimFloorDiv)):
        for args in ((sym, _i64(0)), (_i64(0), sym)):
            result = services.simplify_dim(kind, args)
            assert isinstance(result, expr.Call)
            assert isinstance(result.target, op_cls)
            assert result.args == args

    div_zero = services.simplify_dim("floordiv", (_i64(10), _i64(0)))
    assert isinstance(div_zero, expr.Call)
    assert isinstance(div_zero.target, expr.DimFloorDiv)
    assert div_zero.args == (_i64(10), _i64(0))

    b_true = expr.Constant(type=types.TensorType.from_scalar(expr.DType.i64), value=True)
    bool_arg = services.simplify_dim("add", (b_true, _i64(1)))
    assert isinstance(bool_arg, expr.Call)
    assert isinstance(bool_arg.target, expr.DimAdd)


def test_dim_call_arithmetic_is_pure_construction_in_both_directions() -> None:
    seq = expr.DimVar("S_chain", 1, 1023)
    base = seq - 1

    expressions = (
        base + 8,
        8 + base,
        base - 8,
        8 - base,
        base * 8,
        8 * base,
        base // 8,
        8 // base,
        base % 8,
        8 % base,
    )

    assert all(isinstance(node, expr.Call) for node in expressions)
    assert [type(node.target) for node in expressions] == [
        expr.DimAdd,
        expr.DimAdd,
        expr.DimSub,
        expr.DimSub,
        expr.DimMul,
        expr.DimMul,
        expr.DimFloorDiv,
        expr.DimFloorDiv,
        expr.DimMod,
        expr.DimMod,
    ]


def test_non_dim_calls_do_not_gain_dimension_arithmetic() -> None:
    tensor_value = types.TensorType.from_umat_tensor((8,), expr.DType.f32)
    value = expr.Var(type=tensor_value, name="value")
    ordinary = expr.Call(
        type=tensor_value,
        target=math.Unary(kind=expr.UnaryKind.NEG),
        args=(value,),
    )
    operations = (
        lambda: ordinary + 1,
        lambda: 1 + ordinary,
        lambda: ordinary - 1,
        lambda: 1 - ordinary,
        lambda: ordinary * 1,
        lambda: 1 * ordinary,
        lambda: ordinary // 1,
        lambda: 1 // ordinary,
        lambda: ordinary % 1,
        lambda: 1 % ordinary,
    )

    for operation in operations:
        with pytest.raises(TypeError):
            operation()


OPERATORS = (
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
    ("floordiv", operator.floordiv),
    ("mod", operator.mod),
)


def _var(name: str, dtype: expr.DType, shape: tuple = ()) -> expr.Var:
    type_ = types.TensorType.from_umat_tensor(shape, dtype) if shape else types.TensorType.from_scalar(dtype)
    return expr.Var(name, type=type_)


def test_an_integer_scalar_var_builds_dimension_arithmetic_in_both_directions() -> None:
    """A rank-0 integer value, a leaf of the normal form, combines with any dimension."""
    unit = _var("unit", expr.DType.i64)
    seq = expr.DimVar("S_unit", 1, 1023)
    for other in (8, _i64(8), _var("lane", expr.DType.i32), seq, seq - 1):
        for kind, build in OPERATORS:
            for left, right in ((unit, other), (other, unit)):
                assert build(left, right) == services.simplify_dim(kind, (left, right))


@pytest.mark.parametrize(
    "left, right",
    [
        (_var("unit", expr.DType.i64), _var("scale", expr.DType.f32)),
        (_var("unit", expr.DType.i64), 1.5),
        (
            _var("unit", expr.DType.i64),
            expr.Constant(type=types.TensorType.from_scalar(expr.DType.bool), value=True),
        ),
        (_var("rows", expr.DType.i64, (8,)), 2),
        (_var("scale", expr.DType.f32), 2),
    ],
    ids=["float_var", "float", "bool_constant", "tensor", "float_scalar"],
)
def test_a_var_gains_dimension_arithmetic_only_with_dimension_operands(left, right) -> None:
    for _, build in OPERATORS:
        for a, b in ((left, right), (right, left)):
            with pytest.raises(TypeError):
                build(a, b)


def test_typeinfer_canonicalizes_equivalent_symbolic_shapes() -> None:
    seq = expr.DimVar("S_canonical", 1, 8192)
    verbose = services.simplify_dim(
        "floordiv",
        (
            services.simplify_dim(
                "add",
                (services.simplify_dim("sub", (services.simplify_dim("add", (seq, 0)), 0)), 0),
            ),
            1,
        ),
    )
    def layout(dim):
        return types.ComposedLayout(
            inner=types.Layout(shape=(dim,), strides=(dim,)),
            offset=dim,
            outer=types.ShardLayout(
                layout=types.Layout(shape=(dim,), strides=(dim,)),
                attrs=(types.Broadcast(),),
                mesh=types.Mesh(
                    topologies=(types.Topology("cta", dim),),
                    layout=types.Layout(shape=(dim,), strides=(1,)),
                ),
            ),
        )

    verbose_type = types.TensorType(
        shape=(verbose, 128), dtype=expr.DType.f32, layout=layout(verbose), storage="gmem"
    )
    direct_type = types.TensorType(
        shape=(seq, 128), dtype=expr.DType.f32, layout=layout(seq), storage="gmem"
    )

    inferred = typeinfer.TypeInferVisitor().visit(
        expr.Var(type=verbose_type, name="verbose"), typeinfer.TypeInferContext()
    )

    assert inferred == direct_type
    assert inferred.shape[0] is seq


def test_typeinfer_preserves_an_already_static_type() -> None:
    static = types.TensorType(
        shape=(8, 128), dtype=expr.DType.f32, layout=types.Layout((8, 128), (128, 1)), storage="gmem"
    )

    assert (
        typeinfer.TypeInferVisitor().visit(expr.Var(type=static, name="static"), typeinfer.TypeInferContext())
        is static
    )


def test_a_fully_static_dim_has_one_canonical_int_representation() -> None:
    """TensorType folds integer Constants while preserving symbolic dimensions."""
    ty = types.TensorType(
        shape=(_i64(1), _i64(4), _i64(32), _i64(128)),
        dtype=expr.DType.bf16,
        layout=None,
        storage="gmem",
    )
    assert ty.shape == (1, 4, 32, 128)
    assert all(isinstance(d, int) and not isinstance(d, bool) for d in ty.shape)

    s = expr.DimVar(name="S_ti", lo=1, hi=7)
    mixed = types.TensorType(shape=(s, _i64(128)), dtype=expr.DType.f32, layout=None, storage="gmem")
    assert mixed.shape[0] is s
    assert mixed.shape[1] == 128 and isinstance(mixed.shape[1], int)


def test_constant_dim_arithmetic_normalizes_when_stored_as_an_op_attribute() -> None:
    constructed = services.simplify_dim("mul", (4, 2))
    assert isinstance(constructed, expr.Call)

    reshape = tensor.Reshape(new_shape=(constructed, 16))

    assert reshape.new_shape == tensor.Reshape(new_shape=(8, 16)).new_shape == (8, 16)


def test_a_copied_dim_var_is_the_canonical_one() -> None:
    """A deep copy of a shape keeps its ``DimVar`` identity.

    Test-side deep copies must preserve the canonical ``DimVar`` so a copied
    signature still binds against the dimension its caller wrote.
    """
    s = expr.DimVar(name="S_copy", lo=1, hi=7)
    in_ty = types.TensorType(shape=(s, 8), dtype=expr.DType.f32, layout=None, storage="gmem")

    assert copy.deepcopy(s) is s
    assert copy.deepcopy(in_ty).shape == in_ty.shape
    assert copy.deepcopy([in_ty])[0].shape[0] is s
