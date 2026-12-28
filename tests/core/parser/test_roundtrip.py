"""Parser-owned checks for canonical grid-loop bindings."""

from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, reload, special
from tilefoundry import cli, inspection
from tilefoundry.interfaces import valuation
from tilefoundry.ir import expr

GQA_DECODE = Path(__file__).parents[1] / "ir" / "core" / "gqa_decode.py"


class RoundtripCase(Case):
    """A parsed program checked by the IR it builds or the script it prints."""


@case
class GqaCorrectionReadsOldCarryAndUniqueYield(RoundtripCase):
    path: Path = GQA_DECODE
    name: str | None = "GqaOnline"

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


def test_palette_dtype_contract():
    """Palette descriptors preserve their canonical singleton and value precision after reparse."""
    authored = cli.load_authored_ir(str(Path(__file__).with_name("palette_dtypes.py")))
    rebuilt = reload(inspection.as_script(authored), authored.name)
    for param, width in zip(rebuilt.entry_function().params, (4, 6, 8), strict=True):
        dtype = param.type.dtype
        assert dtype is expr.DType.from_name(f"f16p{width}")
        assert isinstance(dtype, expr.PaletteDType)
        assert (dtype.bit_width, dtype.exponent_bits, dtype.mantissa_bits) == (width, 5, 10)
        assert dtype.value_dtype is expr.DType.f16
