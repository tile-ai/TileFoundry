"""Direct checks of the AMX register projection, which candidate reports do not render."""

from pathlib import Path

import pytest

from tilefoundry import analysis, cli
from tilefoundry.interfaces import schedule, typeinfer, valuation
from tilefoundry.ir import core, expr, hir, types
from tilefoundry.schedule import candidates
from tilefoundry_apple.amx.ir import tir


def test_indexed_matfp_refuses_missing_table() -> None:
    op = tir.MatfpV1(index_mode=tir.IndexMode.X2)
    rmem = expr.StorageKind.RMEM
    operands = (
        types.TensorType((16, 16), expr.DType.f32, types.Layout((16, 16), (64, 1)), rmem),
        types.TensorType((16, 1), expr.DType.f32, types.Layout((16, 1), (1, 0)), rmem),
        types.TensorType((4,), expr.DType.u8, types.Layout((4,), (1,)), rmem),
    )

    args = tuple(expr.Var(f"arg{index}", type=held) for index, held in enumerate(operands))
    call = expr.Call(op, args, type=types.TupleType.Void)
    with pytest.raises(expr.IRError, match="MATFP: this mode requires 4 logical operands"):
        typeinfer.inference_type(call, typeinfer.TypeInferContext(mesh_scope=op.execution_mesh))


def test_matmul_instruction_repeats():
    source = Path(__file__).with_name("Inputs") / "hir_matmul.py"
    program = cli.load_authored_ir(str(source))
    entry = program.entry_function()
    contexts = valuation.index_contexts(
        entry,
        typeinfer.TypeInferContext(module=program, function=entry,
                         target=program.resolve_target(), owner=entry),
    )
    for label, instruction, expected in (
        ("half", tir.Fma16, (1, 2, 2)), ("single", tir.Fma32, (1, 4, 2)),
        ("double", tir.Fma64, (1, 8, 2)),
    ):
        call = next(node for node in core.collect_exprs(entry.body)
                    if isinstance(node, expr.Call) and (expr.value_label(node) or "").split(":")[0] == label)
        ctx = contexts[id(call)]
        attrs, operands = schedule.candidate_operands(call, instruction)
        matches = hir.schedule.match_instruction(instruction, attrs, operands, ctx.mesh_scope, ctx=ctx)
        assert matches
        for match in matches:
            projection = typeinfer.project(match.op, operands, ctx.mesh_scope, bindings=dict(match.path))
            assert projection.repeat == expected, (label, projection.repeat)



def test_candidates_infer_source_from_authored_site():
    source = Path(__file__).with_name("Inputs") / "hir_matmul.py"
    program = cli.load_authored_ir(str(source))

    report = candidates(*analysis.check_program(program, program.entry_function()))

    assert report["source"] == str(source)
