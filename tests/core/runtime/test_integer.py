"""`cpu/integer.h` divides as the IR does, checked by the host compiler.

See [runtime §2.1.2](docs/spec/runtime.md#212-cpuintegerh).
"""

from __future__ import annotations

import itertools
import shutil
import subprocess
from pathlib import Path

import pytest

_INCLUDE = Path(__file__).resolve().parents[3] / "src/tilefoundry/runtime/include"

DIVIDENDS = (-7, -6, -1, 0, 1, 6, 7, -(2**62), 2**62 - 1)
DIVISORS = (-3, -2, -1, 1, 2, 3, 2**40)

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="the check is a host compile")


def test_floor_division_matches_the_evaluator(tmp_path) -> None:
    """Each pair is a `static_assert` against Python's `//` and `%`, which the IR evaluator uses.

    The result keeps the type `a / b` has, so two `int` operands stay 32-bit. The least
    value of a type leaves no remainder by -1, and `next_index` stops at the bound where
    a step would pass the type: a constant evaluation with an overflow does not compile.
    """
    checks = "".join(
        f"static_assert(tilefoundry::floor_div({a}LL, {b}LL) == {a // b}LL);\n"
        f"static_assert(tilefoundry::floor_mod({a}LL, {b}LL) == {a % b}LL);\n"
        for a, b in itertools.product(DIVIDENDS, DIVISORS)
    )
    source = tmp_path / "integer.cpp"
    source.write_text(
        "#include <type_traits>\n"
        "#include <tilefoundry/runtime/cpu/integer.h>\n"
        "static_assert(std::is_same_v<decltype(tilefoundry::floor_div(-7, 2)), int>);\n"
        "static_assert(std::is_same_v<decltype(tilefoundry::floor_mod(-7LL, 2)), long long>);\n"
        "static_assert(tilefoundry::floor_mod(-2147483647 - 1, -1) == 0);\n"
        "static_assert(tilefoundry::floor_mod(-9223372036854775807LL - 1, -1) == 0);\n"
        "static_assert(tilefoundry::next_index(0LL, 10, 3) == 3);\n"
        "static_assert(tilefoundry::next_index(9223372036854775806LL, 9223372036854775807LL, 2)"
        " == 9223372036854775807LL);\n"
        f"{checks}"
    )
    proc = subprocess.run(
        ["c++", "-std=c++17", "-fsyntax-only", f"-I{_INCLUDE}", str(source)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
