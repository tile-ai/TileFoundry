"""Verify TIR bindings and allocation placement."""

from __future__ import annotations

from pathlib import Path

import pytest

from tilefoundry import cli, parser, verifier
from tilefoundry.ir import core, expr, types
from tilefoundry.passes import transforms


def _pf(*stmts) -> core.PrimFunction:
    return core.PrimFunction(name="fn", params=(), body=core.Sequential(body=stmts))


@pytest.mark.parametrize("allocate", (False, True), ids=("let", "allocate"))
def test_binding_requires_fresh_var(allocate):
    """A binding requires a fresh Var anywhere in the function.

    Binding the same Var object twice must raise whether the second binding is
    nested inside the first or a sibling of it — fresh-Var applies across the whole
    function, not merely within the current lexical scope.
    """
    rmem = types.TensorType.from_shape((), storage="rmem")
    v = expr.Var(type=rmem, name="v")

    def binding():
        return core.Allocate(v) if allocate else core.LetStmt(v, expr.Constant(0, type=rmem))

    nested = core.Sequential(body=(binding(), core.Sequential(body=(binding(),))))
    with pytest.raises(expr.VerifyError, match="fresh Var"):
        verifier.verify_prim_function(_pf(nested))

    with pytest.raises(expr.VerifyError, match="fresh Var"):
        verifier.verify_prim_function(_pf(binding(), binding()))


def test_letstmt_rejects_type_mismatch():
    """var.type must equal type_of(value)."""
    t_reg = types.TensorType.from_scalar(expr.DType.f32, storage="rmem")
    t_shared = types.TensorType.from_scalar(expr.DType.f32, storage="smem")
    v = expr.Var(type=t_shared, name="v")
    with pytest.raises(expr.VerifyError, match="!= value.type"):
        verifier.verify_prim_function(_pf(core.LetStmt(v, expr.Constant(0.0, type=t_reg))))


@pytest.mark.parametrize(
    ("statement", "error"),
    (
        ("ptr = T.ptr_of(T.alloc_tensor({tensor}))", "entire right-hand side of an assignment"),
        ("T.fill(T.alloc_tensor({tensor}), 0.0)", "entire right-hand side of an assignment"),
        ("T.alloc_tensor({tensor})", "entire right-hand side of an assignment"),
        ("x = T.alloc_tensor({tensor}, 1)", "one tensor type argument, positional or tensor_type="),
        ("x = T.alloc_tensor(shape={tensor})", "one tensor type argument, positional or tensor_type="),
        ("x = T.alloc_tensor()", "one tensor type argument, positional or tensor_type="),
    ),
    ids=("nested", "argument", "bare", "extra-positional", "wrong-keyword", "missing-argument"),
)
def test_parser_rejects_invalid_allocation(tmp_path, statement, error):
    source = tmp_path / "allocation.py"
    body = statement.format(tensor='Tensor[(), "f32", "rmem"]')
    source.write_text(
        "from tilefoundry.dsl import *\n\n"
        f"@prim_func(output_count=0)\ndef fn():\n    {body}\n"
    )
    with pytest.raises(parser.ParseError, match=error):
        cli.load_authored_ir(f"{source}:fn")


@pytest.mark.parametrize(
    ("type_", "error"),
    (
        (types.TensorType.from_umat_scalar(expr.DType.f32), "storage=umat"),
        (types.TupleType.Void, "must have a TensorType"),
    ),
)
def test_allocate_requires_materialized_tensor(type_, error):
    with pytest.raises(expr.VerifyError, match=error):
        verifier.verify_prim_function(_pf(core.Allocate(expr.Var("buffer", type=type_))))


@pytest.mark.parametrize("shape, storage", [((4,), "gmem"), ((), "rmem")])
def test_a_second_name_for_a_tensor_is_refused(shape, storage):
    tile = types.TensorType.from_shape(shape, expr.DType.f32, storage=storage)
    held, alias = expr.Var("held", type=tile), expr.Var("alias", type=tile)
    with pytest.raises(expr.VerifyError, match="cannot alias a stored tensor Var"):
        verifier.verify_prim_function(_pf(core.Allocate(held), core.LetStmt(alias, held)))


@pytest.mark.parametrize("scope", ("let", "allocate", "if", "for", "mesh"))
def test_var_escape_from_scope_refused(scope):
    """A sibling statement cannot consume a variable held only inside a scope."""
    scalar = types.TensorType.from_shape((), expr.DType.i32, storage="rmem")
    local = expr.Var(type=scalar, name="local")
    zero = expr.Constant(type=scalar, value=0)
    one = expr.Constant(type=scalar, value=1)
    empty = core.Sequential(body=())
    if scope == "let":
        binding = core.Sequential(body=(core.LetStmt(var=local, value=zero),))
    elif scope == "allocate":
        binding = core.Sequential(body=(core.Allocate(local),))
    elif scope == "if":
        condition = expr.Constant(
            type=types.TensorType.from_shape((), expr.DType.bool, storage="rmem"), value=True
        )
        binding = core.If(
            cond=condition,
            then_body=core.Sequential(body=(core.LetStmt(var=local, value=zero),)),
            else_body=empty,
        )
    elif scope == "for":
        binding = core.For(induction_var=local, start=zero, stop=one, step=one, body=empty)
    else:
        mesh = types.Mesh((types.Topology("thread", 1),), types.Layout((1,), (1,)))
        binding = core.MeshScope(mesh=mesh, binding=local, body=empty)
    consumer = core.LetStmt(var=expr.Var(type=scalar, name="escaped"), value=local)
    with pytest.raises(expr.VerifyError, match="local.*used outside the scope that binds it"):
        verifier.verify_prim_function(_pf(binding, consumer))


@pytest.mark.parametrize("step", (0, -1))
def test_for_refuses_a_constant_step_below_one(step):
    """A loop runs while its index is below the stop, so a step below 1 never reaches it."""
    scalar = types.TensorType.from_shape((), expr.DType.i32, storage="rmem")
    loop = core.For(
        induction_var=expr.Var(type=scalar, name="i"),
        start=expr.Constant(type=scalar, value=0),
        stop=expr.Constant(type=scalar, value=4),
        step=expr.Constant(type=scalar, value=step),
        body=core.Sequential(body=()),
    )
    with pytest.raises(expr.VerifyError, match=f"For.step must be at least 1, got {step}"):
        verifier.verify_prim_function(_pf(loop))


@pytest.mark.parametrize("self_reference", (False, True))
def test_letstmt_value_refuses_unbound_var(self_reference):
    """A value cannot read its own binding or a later statement's binding."""
    scalar = types.TensorType.from_shape((), expr.DType.i32, storage="rmem")
    local = expr.Var(type=scalar, name="local")
    consumer = core.LetStmt(
        var=local if self_reference else expr.Var(type=scalar, name="early"),
        value=local,
    )
    binding = core.LetStmt(var=local, value=expr.Constant(type=scalar, value=0))
    with pytest.raises(expr.VerifyError, match="local.*used outside the scope that binds it"):
        verifier.verify_prim_function(_pf(consumer, binding))


def test_verify_rejects_non_ir_node():
    """Lowering recipes must be materialized before entering TIR expression fields."""
    tensor = types.TensorType.from_shape((4,), storage="rmem")
    source = expr.Var(type=tensor, name="source")
    recipe = transforms.View(base=source, starts=(), sizes=(4,), type=tensor)
    function = core.PrimFunction(
        name="recipe",
        params=(source,),
        body=core.Sequential(body=(
            core.LetStmt(
                var=expr.Var(type=tensor, name="leaked"),
                value=recipe,
            ),
        )),
    )
    with pytest.raises(expr.VerifyError, match="non-IR node View"):
        verifier.verify_prim_function(function)


def test_variant_refuses_parent_parameter():
    """Each specialization owns its parameters; the parent's Var is invisible."""
    program = cli.load_authored_ir(str(Path(__file__).parents[1] / "fixtures/tir/parent_parameter.py"))
    function = program.entry_function()
    variant = function.variants[0]
    assert variant.params[0] is not function.params[0]
    variant.body = core.Sequential(body=(core.LetStmt(
        var=expr.Var(type=function.params[0].type, name="escaped"),
        value=function.params[0],
    ),))
    with pytest.raises(expr.VerifyError, match="x.*used outside the scope that binds it"):
        verifier.verify_prim_function(function)
