"""Direct checks of the AMX register projection, which candidate reports do not render."""

from pathlib import Path

from tilefoundry import analysis, cli
from tilefoundry.interfaces import schedule, typeinfer, valuation
from tilefoundry.ir import core, expr, hir
from tilefoundry.schedule import candidates
from tilefoundry_apple.amx.ir import tir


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
            _, projection = schedule.check_call(match.op, operands, ctx.mesh_scope, ctx=ctx)
            assert projection.repeat == expected, (label, projection.repeat)



def test_candidates_infer_source_from_authored_site():
    source = Path(__file__).with_name("Inputs") / "hir_matmul.py"
    program = cli.load_authored_ir(str(source))

    report = candidates(*analysis.check_program(program, program.entry_function()))

    assert report["source"] == str(source)
