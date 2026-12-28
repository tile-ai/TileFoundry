"""The reduce tag table and the Partial attr both name a ``ReduceKind``.

See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
"""

from __future__ import annotations

from tilefoundry.ir import expr
from tilefoundry_nvidia.cuda.codegen import tir


def test_every_reduce_kind_has_a_runtime_tag() -> None:
    """The table covers the enumeration exactly, with nothing dangling."""
    assert set(tir.REDUCE_TAG) == set(expr.ReduceKind)
