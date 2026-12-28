"""Direct PatternPrinter refusal for an operation with the wrong operand storage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tilefoundry import cli, inspection
from tilefoundry.ir import core, expr, pattern
from tilefoundry_nvidia.cuda.ir.tir import nn


def test_operand_refusal_names_failed_pattern() -> None:
    function = cli.load_authored_ir(
        str(Path(__file__).parents[1] / "schedule" / "tir_wgmma_a_k_major.py")
    ).lookup("gemm")
    rejected = None

    class RejectOne(core.StmtVisitor[None]):
        def visit_Evaluate(self, stmt: core.Evaluate, ctx=None) -> None:
            nonlocal rejected
            if rejected is not None or not isinstance(getattr(stmt.callable, "atom", None), nn.Wgmma):
                return
            op = stmt.callable
            lhs = next(param for param in expr.schema_of(type(op)).signature if param.name == "lhs")
            declared = lhs.pattern.read_on(op)
            matcher = pattern.Matcher(dict(op.atom.bindings))
            assert not matcher.match(declared, replace(stmt.args[1].type, storage=expr.StorageKind.GMEM))
            rejected = inspection.PatternPrinter().refusal(matcher.refusal)

    RejectOne().visit(function.body)
    assert rejected is not None
    assert "gmem" in rejected
    assert "smem" in rejected
