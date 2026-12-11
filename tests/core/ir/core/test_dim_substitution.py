"""Choosing an extent for a dimension that was declared as a range."""

from __future__ import annotations

import pytest

from tilefoundry import services
from tilefoundry.interfaces import access, typeinfer
from tilefoundry.ir import core, dim, expr, types
from tilefoundry.ir.hir import tensor

CTX = expr.DimVar("ctx_len", 1, 262144)


SEQ = expr.DimVar("seq_len", 1, 4)


def _tensor(*shape) -> types.TensorType:
    return types.TensorType(shape=tuple(shape), dtype=expr.DType.f32, layout=None, storage="gmem")


def test_a_bound_dimension_becomes_the_extent_it_was_given() -> None:
    bound = dim.substitute_dims(_tensor(1, CTX, 4, 128), {"ctx_len": 4096})

    assert bound.shape == (1, 4096, 4, 128)
    assert not dim.has_symbolic_dims(bound)


def test_an_unbound_dimension_stays_a_range() -> None:
    """A context length is chosen while the sequence length stays open.

    A context length is chosen while the sequence length stays open, so
    binding one dimension must not demand the others.
    """
    bound = dim.substitute_dims(_tensor(1, SEQ, CTX, 128), {"seq_len": 1})

    assert bound.shape == (1, 1, CTX, 128)
    assert dim.var_names(bound) == ("ctx_len",)
    assert dim.has_symbolic_dims(bound)


def test_arithmetic_over_a_bound_dimension_folds_to_its_value() -> None:
    """Test arithmetic over a bound dimension folds to its value.

    A shape written as a division has to become a number, or the analysis
    inherits an expression it cannot count.
    """
    folded = dim.substitute_dims(_tensor(1, CTX // 8), {"ctx_len": 4096})

    assert folded.shape == (1, 512)


def test_arithmetic_over_an_unbound_dimension_is_left_alone() -> None:
    expression = CTX // 8
    assert dim.substitute_shape_entry(expression, {"seq_len": 1}) is expression


def test_a_tuple_substitutes_every_leaf() -> None:
    pair = types.TupleType(fields=(_tensor(1, CTX), _tensor(CTX, 8)))

    bound = dim.substitute_dims(pair, {"ctx_len": 64})

    assert [field.shape for field in bound.fields] == [(1, 64), (64, 8)]


def test_an_extent_outside_the_declared_range_is_refused() -> None:
    """The declaration states what the model was written to handle.

    The declaration states what the model was written to handle. Accepting
    a length outside it would report an answer for a program nobody wrote.
    """
    with pytest.raises(dim.SubstitutionError, match=r"\[1, 262144\] and cannot take"):
        dim.substitute_dims(_tensor(CTX), {"ctx_len": 262145})

    with pytest.raises(dim.SubstitutionError, match="cannot take 0"):
        dim.substitute_dims(_tensor(CTX), {"ctx_len": 0})

    assert dim.substitute_dims(_tensor(CTX), {"ctx_len": 262144}).shape == (262144,)


def test_dim_var_bounds_are_closed() -> None:
    """DimVar envelopes include both endpoints, like specialization ranges."""
    assert dim.substitute_dims(_tensor(CTX), {"ctx_len": CTX.lo}).shape == (CTX.lo,)
    assert dim.substitute_dims(_tensor(CTX), {"ctx_len": CTX.hi}).shape == (CTX.hi,)


def test_a_non_integer_extent_is_refused() -> None:
    with pytest.raises(dim.SubstitutionError, match="takes an integer extent"):
        dim.substitute_dims(_tensor(CTX), {"ctx_len": 4096.0})

    with pytest.raises(dim.SubstitutionError, match="takes an integer extent"):
        dim.substitute_dims(_tensor(CTX), {"ctx_len": True})


def test_a_type_with_nothing_to_bind_is_returned_unchanged() -> None:
    """Identity, not a copy: a caller comparing before and after should see that nothing happened.

    Identity, not a copy: a caller comparing before and after should see
    that nothing happened.
    """
    static = _tensor(1, 64, 128)

    assert dim.substitute_dims(static, {"ctx_len": 4096}) is static
    assert dim.var_names(static) == ()


def test_the_dimensions_present_are_reported_in_first_seen_order() -> None:
    assert dim.var_names(_tensor(1, SEQ, CTX)) == ("seq_len", "ctx_len")
    assert dim.var_names(_tensor(CTX, CTX)) == ("ctx_len",)
    assert dim.var_names(types.TupleType(fields=(_tensor(SEQ), _tensor(CTX)))) == (
        "seq_len",
        "ctx_len",
    )


_CTA = types.Topology("cta", CTX)
_THREAD = types.Topology("thread", 128)
_MESH = types.Mesh((_CTA, _THREAD), types.Layout(((SEQ,), (128,)), ((128,), (1,))), ("c", "t"))


def _sharded() -> types.TensorType:
    layout = types.ShardLayout(
        types.ComposedLayout(types.Swizzle(1, 0, 1), 0, types.Layout((SEQ, 128))),
        (types.Split(0), types.Split(1)),
        _MESH,
    )
    return types.TensorType(shape=(SEQ, 128), dtype=expr.DType.f32, layout=layout, storage="rmem")


def test_a_type_visitor_reads_every_dimension_in_field_order() -> None:
    """Shape, then the shard layout's layout, then its mesh: topologies before layout."""

    class Entries(types.TypeVisitor[None]):
        def visit_dim(self, entry, seen):
            seen.append(entry)

    seen = []
    Entries().visit(_sharded(), seen)
    assert seen == [SEQ, 128, SEQ, 128, 128, 1, 0, CTX, 128, SEQ, 128, 128, 1]
    assert dim.var_names(_sharded()) == ("seq_len", "ctx_len")


def test_a_type_mutator_rebuilds_only_what_changed() -> None:
    sharded = _sharded()
    assert types.TypeMutator().visit(sharded) is sharded
    bound = dim.substitute_dims(sharded, {"ctx_len": 8})
    assert bound.layout.layout is sharded.layout.layout
    assert bound.layout.mesh.topologies == (types.Topology("cta", 8), _THREAD)
    assert bound.layout.mesh.layout is _MESH.layout
    assert bound.layout.mesh.names == ("c", "t")


def test_a_topology_layout_or_mesh_is_bound_and_normalized_directly() -> None:
    assert dim.substitute_dims(_CTA, {"ctx_len": 8}) == types.Topology("cta", 8)
    assert dim.substitute_dims(_MESH, {"seq_len": 2}).layout == types.Layout(((2,), (128,)), ((128,), (1,)))
    written = types.Topology("thread", services.simplify_dim("mul", (32, 4)))
    assert dim.canonicalize_dims(written) == types.Topology("thread", 128)
    module = core.Module("m", (), topologies=(written,))
    assert module.topologies == (types.Topology("thread", 128),)


def test_an_offset_over_a_scalar_is_normalized_without_a_dimvar() -> None:
    """A window over a mesh coordinate holds no `DimVar`; its offset is still stored normalized."""
    unit = expr.Var("unit", type=types.TensorType.from_scalar(expr.DType.i64))
    stride = services.simplify_dim("mul", (3072, unit))
    window = types.ComposedLayout(None, services.simplify_dim("add", (stride, 0)), types.Layout((4, 8), (8, 1)))
    stored = dim.canonicalize_dims(
        types.TensorType(shape=(4, 8), dtype=expr.DType.f32, layout=window, storage="smem")
    )
    assert stored.layout.offset == services.normalize_dim(stride)
    assert stored.layout.offset != window.offset
    whole = _tensor(4, 8)
    assert dim.canonicalize_dims(whole) is whole


_UNIT = expr.Var("unit", type=types.TensorType.from_scalar(expr.DType.i64))
_ROWS = expr.Var("rows", type=types.TensorType.from_scalar(expr.DType.i64))
_HEIGHT = expr.DimVar("height", 64, 64)
_SQUARE = types.Layout((64, 64), (64, 1))


def _alone(value):
    """Dimension arithmetic whose normal form is *value* alone."""
    return services.simplify_dim("mul", (1, value))


def _held(shape, layout) -> types.TensorType:
    return types.TensorType(shape=shape, dtype=expr.DType.f16, layout=layout, storage="smem")


def _runtime_leaves(value) -> list[expr.Var]:
    if isinstance(value, expr.Var):
        return [value]
    if isinstance(value, expr.Call):
        return [leaf for arg in value.args for leaf in _runtime_leaves(arg)]
    return []


_OFFSET_ALONE = _held((64, 64), types.ComposedLayout(None, _alone(_UNIT), _SQUARE))
_UNIT_PLUS_16 = services.simplify_dim("add", (_UNIT, 16))
_ROW_MAJOR = _held((64, _alone(_ROWS)), types.Layout((64, _alone(_ROWS)), (_alone(_ROWS), 1)))
_PAIR = _held((2, _alone(_ROWS)), None)
_TWICE = services.simplify_dim("mul", (2, _ROWS))
_ROWS_PLUS_1 = services.simplify_dim("add", (_ROWS, 1))


def _extent(held):
    return held.shape[1]


@pytest.mark.parametrize(
    ("written", "stored_at", "read", "expected"),
    [
        pytest.param(
            _OFFSET_ALONE,
            lambda held: held.layout.offset,
            lambda held: held.layout((0, 16)),
            _UNIT_PLUS_16,
            id="composed-index",
        ),
        pytest.param(
            _OFFSET_ALONE,
            lambda held: held.layout.offset,
            lambda held: types.domain_offset((0, 16), held.layout)[0].offset,
            _UNIT_PLUS_16,
            id="domain-offset",
        ),
        pytest.param(
            _held((64, 64), types.ComposedLayout(types.Swizzle(3, 4, 3), _alone(_UNIT), _SQUARE)),
            lambda held: held.layout.offset,
            lambda held: types.layout_algebra.slice_and_offset((None, 16), held.layout)[0].offset,
            _UNIT_PLUS_16,
            id="swizzled-slice",
        ),
        pytest.param(
            _held((2, _alone(_ROWS)), None),
            lambda held: held.shape[1],
            lambda held: types.size(held.shape),
            services.simplify_dim("mul", (2, _ROWS)),
            id="shape-size",
        ),
        pytest.param(
            _held(
                (_HEIGHT, 64),
                types.ComposedLayout(None, _alone(_UNIT), types.Layout((_HEIGHT, 64), (64, 1))),
            ),
            lambda held: held.layout.offset,
            lambda held: held.layout((0, 16)),
            _UNIT_PLUS_16,
            id="dimvar-type-index",
        ),
        pytest.param(
            _ROW_MAJOR,
            lambda held: held.layout.shape[1],
            lambda held: types.cosize(held.layout),
            services.simplify_dim("mul", (64, _ROWS)),
            id="cosize",
        ),
        pytest.param(
            _ROW_MAJOR,
            lambda held: held.layout.strides[0],
            lambda held: types.layout_algebra.coalesce(held.layout).shape,
            services.simplify_dim("mul", (64, _ROWS)),
            id="coalesce",
        ),
        pytest.param(
            _ROW_MAJOR,
            lambda held: held.layout.strides[0],
            lambda held: types.layout_algebra.composition(held.layout, (types.Layout(16, 1), None)).strides[0],
            _ROWS,
            id="composition",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.layout_algebra.composition(
                types.Layout((2, 4), (1, 4)), types.Layout(4, _extent(held)), major="col"
            ).strides[1],
            services.simplify_dim("mul", (4, services.simplify_dim("floordiv", (_ROWS_PLUS_1, 2)))),
            id="composition-by-a-runtime-stride",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.int_tuple.sum(held.shape),
            services.simplify_dim("add", (2, _ROWS)),
            id="sum",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.int_tuple.round_up(_extent(held), 4),
            services.simplify_dim(
                "mul", (services.simplify_dim("floordiv", (services.simplify_dim("add", (_ROWS, 3)), 4)), 4)
            ),
            id="round-up",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.int_tuple.shape_div(_extent(held), 1),
            _ROWS,
            id="shape-div-by-one",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.int_tuple.safe_div(_extent(held), 2),
            services.simplify_dim("floordiv", (_ROWS, 2)),
            id="safe-div",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.int_tuple.elem_scale(_extent(held), (2, 3)),
            services.simplify_dim("mul", (6, _ROWS)),
            id="elem-scale",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.idx2crd(13, held.shape, (1, 2), major="col")[1],
            services.simplify_dim("mod", (6, _ROWS)),
            id="idx2crd",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.layout_algebra.coalesce((_extent(held), _extent(held))),
            services.simplify_dim("mul", (_ROWS, _ROWS)),
            id="coalesce-runtime-extents",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.layout_algebra.downcast(_extent(held), 2),
            _TWICE,
            id="downcast-shape",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.layout_algebra.downcast(types.Layout(_extent(held), 1), 2).shape,
            _TWICE,
            id="downcast-contiguous-extent",
        ),
        pytest.param(
            _PAIR,
            _extent,
            lambda held: types.layout_algebra.downcast(
                types.Layout((_extent(held), 2), (1, _extent(held))), 2
            ).strides[1],
            _TWICE,
            id="downcast-outer-stride",
        ),
    ],
)
def test_a_dimension_stored_as_one_runtime_value_is_read_as_that_value(
    written, stored_at, read, expected
) -> None:
    """A stored dimension may normalize to a runtime scalar alone; layout arithmetic reads it."""
    (runtime,) = set(_runtime_leaves(services.normalize_dim(expected)))
    stored = dim.canonicalize_dims(written)
    assert stored_at(stored) is runtime
    value = services.normalize_dim(read(stored))
    assert value == services.normalize_dim(expected)
    assert all(one is runtime for one in _runtime_leaves(value))


@pytest.mark.parametrize(
    ("spelled", "projects"),
    [
        pytest.param(lambda value: types.Layout((4, value), (1, 4)), True, id="extent"),
        pytest.param(lambda value: types.Layout(4, value), False, id="stride"),
    ],
)
def test_a_runtime_value_in_a_layout_projects_as_twice_that_value(spelled, projects) -> None:
    """A stored runtime value in a mode's extent or stride is judged as ``2 * rows`` there is.

    The extent projects. A symbolic stride is not shown to be a multiple of the modes below it,
    so that layout does not, as for ``1 * rows`` on main.
    """
    rows = _extent(dim.canonicalize_dims(_PAIR))
    assert rows is _ROWS
    judged = types.layout_algebra.is_inverse_projectable
    assert judged(spelled(rows)) is judged(spelled(_TWICE)) is projects


def test_a_logical_axis_over_one_runtime_value_is_named_as_over_twice_that_value() -> None:
    """``logical_term`` rebuilds the axis a stored ``rows`` sizes as it does for ``2 * rows``."""
    held = dim.canonicalize_dims(_PAIR)
    assert _extent(held) is _ROWS
    twice = _held((2, _TWICE), None)
    names = ("d0", "j1")
    assert access.logical_term(names, held, held, 1) == access.logical_term(names, twice, twice, 1) == "j1"


def _transposed(x: expr.Var) -> tuple[tuple[expr.Var, ...], expr.Call]:
    swapped = types.TensorType((x.type.shape[1], 2), expr.DType.f32, None, expr.StorageKind.GMEM)
    return (x,), expr.Call(tensor.Transpose(perm=(1, 0)), (x,), type=swapped)


def _inserted(x: expr.Var) -> tuple[tuple[expr.Var, ...], expr.Call]:
    whole = types.TensorType((2, 64), expr.DType.f32, types.Layout((2, 64), (64, 1)), expr.StorageKind.GMEM)
    dst = expr.Var("dst", type=whole)
    starts = (dim.i64_const(0), dim.i64_const(0))
    offsets = expr.Tuple(starts, type=types.TupleType(tuple(start.type for start in starts)))
    return (dst, x), expr.Call(tensor.InsertSlice(), (dst, x, offsets), type=whole)


def _inserted_into(x: expr.Var) -> tuple[tuple[expr.Var, ...], expr.Call]:
    part = types.TensorType((2, 4), expr.DType.f32, types.Layout((2, 4), (4, 1)), expr.StorageKind.GMEM)
    update = expr.Var("update", type=part)
    starts = (dim.i64_const(0), dim.i64_const(0))
    offsets = expr.Tuple(starts, type=types.TupleType(tuple(start.type for start in starts)))
    return (update, x), expr.Call(tensor.InsertSlice(), (x, update, offsets), type=x.type)


@pytest.mark.parametrize(
    "op", [_transposed, _inserted, _inserted_into], ids=["transpose", "insert-slice", "insert-into"]
)
@pytest.mark.parametrize(
    "extent",
    [_alone(_ROWS), services.simplify_dim("add", (_ROWS, 0))],
    ids=["one-times-rows", "rows-plus-zero"],
)
def test_an_op_over_a_parameter_stored_as_one_runtime_value_walks_that_value(op, extent) -> None:
    """A parameter ``(2, 1 * rows)`` is stored as ``(2, rows)``; inference walks ``rows`` itself.

    Every parameter the Op's relations name is that ``rows``, whether it sizes the value the Op
    walks (Transpose, InsertSlice into it) or the window it reads (InsertSlice of it).
    """
    held = types.TensorType((2, extent), expr.DType.f32, types.Layout((2, extent), (extent, 1)), expr.StorageKind.GMEM)
    params, body = op(expr.Var("x", type=held))
    function = core.Function.from_parts(name="f", params=params, body=body, return_type=body.type)
    assert function.params[-1].type.shape[1] is _ROWS
    inferred = typeinfer.infer_function(function, typeinfer.TypeInferContext())
    assert [services.normalize_dim(extent) for extent in inferred.body.type.shape] == [
        services.normalize_dim(extent) for extent in body.type.shape
    ]
    ctx = typeinfer.TypeInferContext()
    typeinfer.inference_type(inferred.body, ctx)
    walked = [value for relation in access.relations_of(inferred.body, ctx) for value in relation.values.values()]
    assert walked and all(value is _ROWS for value in walked)
