"""Identity mutation across CUDA statement subclasses."""

from __future__ import annotations

from tilefoundry.ir import core, expr, types
from tilefoundry.ir.hir import math
from tilefoundry.ir.tir import memory
from tilefoundry_nvidia.cuda.ir.tir import nn


def _var(name: str, type_: types.TensorType | None = None) -> expr.Var:
    return expr.Var(name=name, type=type_ or types.TensorType.from_scalar(expr.DType.f32, storage="rmem"))


def _eval_call(op: expr.Op, *args: expr.Expr) -> core.Evaluate:
    return core.Evaluate(callable=op, args=args)


def test_stmt_mutator_covers_all_subclasses_with_identity_invariant() -> None:
    """Every Stmt subclass round-trips through identity ``StmtMutator``."""
    index = types.TensorType.from_scalar(expr.DType.i32, storage="rmem")
    i = _var("i", index)
    binding = _var("mvar")
    value = _var("z")
    negate = expr.Call(type=value.type, target=math.Unary(kind=expr.UnaryKind.NEG), args=(value,))

    def _seq(*items) -> core.Sequential:
        return core.Sequential(body=tuple(items))

    stmts = (
        core.LetStmt(var=_var("y"), value=negate),
        core.Return(),
        core.For(
            induction_var=i,
            start=expr.Constant(value=0, type=index),
            stop=expr.Constant(value=8, type=index),
            step=expr.Constant(value=1, type=index),
            body=_seq(_eval_call(memory.Copy(), _var("s"), _var("d"))),
        ),
        core.While(cond=_var("c"), body=_seq(_eval_call(memory.Copy(), _var("s2"), _var("d2")))),
        core.If(cond=_var("c2"), then_body=_seq(), else_body=_seq()),
        core.MeshScope(
            mesh=types.Mesh((types.Topology(name="chip", size=2),), types.Layout((2,), (1,)), ("g",)),
            binding=binding,
            body=_seq(_eval_call(memory.Copy(), _var("s3"), _var("d3"))),
        ),
        _eval_call(memory.Copy(), _var("s4"), _var("d4")),
        _eval_call(memory.Fill(), _var("t"), expr.Constant(value=0.0, type=binding.type)),
        _eval_call(nn.TiledMma(atom=nn.Mma()), _var("L"), _var("R"), _var("A")),
        core.Sequential(body=()),
    )
    m = core.StmtMutator()
    for s in stmts:
        assert m.visit(s) is s, f"identity broken on {type(s).__name__}"
