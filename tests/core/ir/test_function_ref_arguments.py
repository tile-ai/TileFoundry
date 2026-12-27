"""A FunctionRef separates leading run-time indices from callee operands."""

import pytest

from tilefoundry.ir import core


@pytest.mark.parametrize(
    "ref,indices,payload",
    [
        (core.FunctionRef(("mm",), None), (), ("x", "w")),
        (core.FunctionRef(("layers", None), None), ("index",), ("x", "w")),
        (core.FunctionRef(("layers", 0), None), (), ("x", "w")),
        (core.FunctionRef((), "add"), (), ("x", "y", "out")),
    ],
)
def test_arguments_exclude_run_time_instance_indices(ref, indices, payload):
    assert ref.arguments((*indices, *payload)) == payload
