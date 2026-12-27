"""Parser-owned checks for canonical grid-loop bindings."""

from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, special
from tilefoundry import inspection
from tilefoundry.interfaces import valuation

FIXTURES = Path(__file__).parents[1] / "fixtures"
GQA_DECODE = FIXTURES / "placed" / "gqa_decode.py"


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


























CASES = special(RoundtripCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_roundtrip_case(case: RoundtripCase) -> None:
    check_case(case)
