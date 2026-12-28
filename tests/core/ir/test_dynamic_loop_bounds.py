"""Resolve symbolic bounds in a supplied environment.

See [evaluator §5](docs/spec/evaluator.md#5-loopregion).
"""

from tilefoundry.interfaces import evaluator
from tilefoundry.ir import dim, expr


def test_dynamic_bounds_resolve_from_shapes():
    n = expr.DimVar("seq_len", 1, 99)
    assert evaluator.resolve_dim(dim.ceildiv(n, 4), {"seq_len": 10}) == 3
    assert evaluator.resolve_dim(dim.ceildiv(n, 4), {"seq_len": 8}) == 2
    assert evaluator.resolve_dim(n, {"seq_len": 7}) == 7
    assert evaluator.resolve_dim(5, {}) == 5
