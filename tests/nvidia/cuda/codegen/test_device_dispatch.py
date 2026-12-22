"""Which variant runs is decided on the card, not before the launch.

The variants of a prototype cannot differ in launch geometry -- a translation
unit specializes ``topology_size`` once for every kernel in it -- so there is
nothing for the host to gain by choosing between them. One symbol, one kernel,
one branch on the extent the call already carries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.core._corpus import Case, case, check_case, special
from tilefoundry import codegen
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
SQUARE = Path(__file__).parents[1] / "fixtures" / "tir" / "square.py"


def _source(square, target) -> str:
    root = codegen.build_context(square)
    group = next(group for group in root.groups if group.target == target)
    emitter = target.resolve(codegen.CppEmitter, root, group)
    for fn in group.functions:
        emitter.visit(fn)
    return emitter.finish().source


class DeviceDispatchCase(Case):
    """The device and host sources emitted for one shape-dispatched program."""


@case
class SquareDispatch(DeviceDispatchCase):
    path: Path = SQUARE

    def guard(self, state, problems):
        device = _source(state, _CUDA)
        launcher = f"{codegen.mangle(state, state.square_device)}_launch"
        problems.run("one kernel and one shim", self.one_kernel_one_shim, device, launcher)
        problems.run("kernel branches on the extent", self.kernel_branches_on_extent, device)
        problems.run("host makes one call", self.host_makes_one_call, _source(state, state.entry_function().target), launcher)

    @staticmethod
    def one_kernel_one_shim(source, launcher):
        assert source.count("__global__") == 1
        assert source.count(f'extern "C" const char* {launcher}(') == 2
        assert "square_small" not in source
        assert "square_large" not in source

    @staticmethod
    def kernel_branches_on_extent(source):
        """The subject is a parameter, because the type said that axis was open."""
        assert "if ((1 <= x_shape_0) && (x_shape_0 <= 127))" in source
        assert "} else if ((128 <= x_shape_0) && (x_shape_0 <= 255))" in source
        assert "__trap();" in source

    @staticmethod
    def host_makes_one_call(source, launcher):
        """No ``if`` / ``else`` over N shims: the host writes the one call the table names."""
        assert source.count(f"{launcher}(") == 2
        assert "else" not in source


CASES = special(DeviceDispatchCase)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_device_dispatch_case(case: DeviceDispatchCase) -> None:
    check_case(case)
