"""Program-test lint rejects silent directive typos, unchecked runs and IR in unit tests."""

from pathlib import Path

import pytest

from scripts import program_test_lint

INPUTS = Path(__file__).parent / "Inputs"


@pytest.mark.parametrize(
    "fixture,unit,line,message",
    [
        ("check_misspelled.txt", False, 2, "unrecognized FileCheck directive"),
        ("check_next_misspelled.txt", False, 2, "unrecognized FileCheck directive"),
        ("check_missing.txt", False, 1, "RUN must check output"),
        ("unit_infer_call.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_make_call.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_ir.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_tf.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_cli.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_cli_no_program_path.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_analysis_alias.txt", True, 4, "Can a DSL program show this behavior?"),
        ("unit_node_builder.txt", True, 4, "Can a DSL program show this behavior?"),
        ("unit_model_graph.txt", True, 4, "Can a DSL program show this behavior?"),
        ("unit_model_evaluator.txt", True, 4, "Can a DSL program show this behavior?"),
        ("unit_fstring.txt", True, 2, "Can a DSL program show this behavior?"),
        ("unit_case.txt", True, 1, "Can a DSL program show this behavior?"),
        ("unit_cases.txt", True, 1, "Can a DSL program show this behavior?"),
    ],
)
def test_invalid_test_reports_its_line(fixture, unit, line, message):
    path = program_test_lint.ROOT / "tests/core/parser" / ("test_lint_case.py" if unit else "lint_case.py")
    found = program_test_lint.findings(path, (INPUTS / fixture).read_text(), set())
    assert (line, message) in [(row, detail[:len(message)]) for row, detail in found]


@pytest.mark.parametrize(
    "fixture,unit",
    [("valid_program.txt", False), ("valid_unit.txt", True), ("valid_target_and_model_unit.txt", True)],
)
def test_valid_test_has_no_findings(fixture, unit):
    path = program_test_lint.ROOT / "tests/core/parser" / ("test_lint_case.py" if unit else "lint_case.py")
    assert program_test_lint.findings(path, (INPUTS / fixture).read_text(), set()) == []


def test_migration_entry_must_still_need_ir():
    relative = "tests/core/parser/test_lint_case.py"
    path = program_test_lint.ROOT / relative
    assert program_test_lint.findings(path, (INPUTS / "unit_ir.txt").read_text(), {relative}) == []
    found = program_test_lint.findings(path, (INPUTS / "valid_unit.txt").read_text(), {relative})
    assert found == [(1, "migration list entry no longer contains IR; remove it")]
