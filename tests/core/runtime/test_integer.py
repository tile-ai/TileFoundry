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
    proc = compile_check(source)
    assert proc.returncode == 0, proc.stderr


def compile_check(source: Path) -> subprocess.CompletedProcess:
    """The host compiler's syntax check of *source*, which runs every `static_assert`."""
    return subprocess.run(
        ["c++", "-std=c++17", "-fsyntax-only", f"-I{_INCLUDE}", str(source)],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("call", "refusal"),
    [
        ("floor_div(-7, 2u)", "floor_div: codegen casts an unsigned operand first"),
        ("floor_mod(-7, 2u)", "floor_mod: codegen casts an unsigned operand first"),
        ("next_index(0u, 10, 3)", "next_index: a loop index is signed"),
    ],
    ids=["floor_div", "floor_mod", "next_index"],
)
def test_an_unsigned_type_does_not_compile(tmp_path, call, refusal) -> None:
    """C++ would compute these unsigned, so each helper refuses the type, not the value."""
    source = tmp_path / "unsigned.cpp"
    source.write_text(
        f"#include <tilefoundry/runtime/cpu/integer.h>\nauto held = tilefoundry::{call};\n"
    )
    proc = compile_check(source)
    assert proc.returncode != 0 and refusal in proc.stderr, proc.stderr


def test_a_host_unit_reaches_the_helpers_through_the_runtime_header(tmp_path) -> None:
    """Codegen calls the helpers in a host unit that includes only ``cpu/runtime.h``."""
    source = tmp_path / "host.cpp"
    source.write_text(
        "#include <tilefoundry/runtime/cpu/runtime.h>\n"
        "static_assert(tilefoundry::floor_div(-7, 2) == -4);\n"
    )
    proc = compile_check(source)
    assert proc.returncode == 0, proc.stderr
