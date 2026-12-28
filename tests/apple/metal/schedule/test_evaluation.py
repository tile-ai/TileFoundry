"""Independent numeric references and direct API checks not expressible by a program."""

from __future__ import annotations

from pathlib import Path

import pytest

from tilefoundry import cli, utils
from tilefoundry import core as runtime
from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core, expr, hir, types
from tilefoundry_apple.metal.ir import tir

INPUTS = Path(__file__).with_name("Inputs")
LANE = utils.torch.arange(32, dtype=utils.torch.int32).repeat(2, 1)
WIDE = LANE.long().index_fill(1, utils.torch.tensor([7]), 0xFFFFFFF0).to(utils.torch.uint32)


def u16(value):
    """A rank-zero u16 operand: a shuffle selector or delta."""
    return utils.torch.tensor(value, dtype=utils.torch.uint16)


def _ballot_inputs(selector):
    return (LANE % 2 == 0,)


def _check_ballot(module, result, inputs):
    assert result.tolist() == [[1431655765]] * 2


def _prefix_inputs(selector):
    return (LANE, WIDE)


def _check_prefix(module, result, inputs):
    exclusive, inclusive = result
    assert exclusive.tolist() == [[t * (t - 1) // 2 for t in range(32)]] * 2
    assert inclusive[:, 7].tolist() == [(4294967280 + 21) % 2**32] * 2


def _reduce_inputs(selector):
    return (LANE, WIDE, utils.torch.tensor([[1.0], [2.0]]))


def _check_reduce(module, result, inputs):
    total, largest, wide_largest, resolved = result
    assert total.tolist() == [[496]] * 2
    assert largest.tolist() == [[31]] * 2
    assert wide_largest.tolist() == [[4294967280]] * 2
    assert resolved.tolist() == [[1.0], [2.0]]


def _shuffle_inputs(selector):
    return (LANE, WIDE, u16(1), u16(5))


def _check_shuffle(module, result, inputs):
    down, broadcast, up = result
    assert down.tolist() == [[(t + 1) % 32 for t in range(32)]] * 2
    assert broadcast.tolist() == [[5] * 32] * 2
    assert up[:, 8].tolist() == [4294967280] * 2


def _shuffle_fill_inputs(selector):
    return (LANE, LANE + 100, u16(1))


def _check_shuffle_fill(module, result, inputs):
    assert result.tolist() == [[t + 107 if t % 8 == 0 else t - 1 for t in range(32)]] * 2


def _shuffle_fill_outside_inputs(selector):
    return (LANE, LANE, u16(9))


def _shuffle_outside_inputs(selector):
    return (LANE, utils.torch.full((2, 32), 40, dtype=utils.torch.uint16))


def _ldmatrix_inputs(selector):
    return (utils.torch.arange(128.0).reshape(2, 8, 8),)


def _check_ldmatrix(module, result, inputs):
    (a,) = inputs
    assert utils.torch.equal(result, a.mT)
    held = next(
        (
            node.type
            for node in core.collect_exprs(module.entry_function().body)
            if isinstance(node, expr.Call)
            and isinstance(node.target, hir.schedule.ScheduleOp)
            and isinstance(node.target.op, tir.LdMatrix)
        )
    )
    fragment = runtime.ShardTensor(held, result)
    seen = []
    for thread in range(64):
        group, lane = divmod(thread, 32)
        row = (lane >> 1 & 3) + (lane >> 4 & 1) * 4
        col = (lane & 1) * 2 + (lane >> 3 & 1) * 4
        local = fragment.to_local(types.Placement({"thread": thread})).flatten().tolist()
        assert local == result[group, row, col : col + 2].tolist(), thread
        seen.extend(local)
    assert sorted(seen) == list(range(128))


def _load(source, selector):
    path = INPUTS / source
    return cli.load_authored_ir(f"{path}:{selector}" if selector else str(path))


@pytest.mark.parametrize(
    ("source", "selector", "make_inputs", "check_value", "refusal"),
    [
        pytest.param("ballot.py", None, _ballot_inputs, _check_ballot, None, id="scheduled/ballot"),
        pytest.param("prefix.py", None, _prefix_inputs, _check_prefix, None, id="scheduled/prefix"),
        pytest.param("reduce.py", None, _reduce_inputs, _check_reduce, None, id="scheduled/reduce"),
        pytest.param(
            "shuffle.py", None, _shuffle_inputs, _check_shuffle, None, id="scheduled/shuffle"
        ),
        pytest.param(
            "shuffle_fill.py",
            None,
            _shuffle_fill_inputs,
            _check_shuffle_fill,
            None,
            id="scheduled/shuffle_fill",
        ),
        pytest.param(
            "shuffle_fill_outside.py",
            None,
            _shuffle_fill_outside_inputs,
            None,
            "outside the group",
            id="scheduled/shuffle_fill_outside",
        ),
        pytest.param(
            "shuffle_outside.py",
            None,
            _shuffle_outside_inputs,
            None,
            "outside the group",
            id="scheduled/shuffle_outside",
        ),
        pytest.param(
            "ldmatrix.py", None, _ldmatrix_inputs, _check_ldmatrix, None, id="scheduled/ldmatrix"
        ),
    ],
)
def test_evaluator_matches_independent_reference(
    source, selector, make_inputs, check_value, refusal
):
    module = _load(source, selector)
    inputs = make_inputs(selector)
    if refusal is not None:
        with pytest.raises(evaluator.EvalError, match=refusal):
            evaluator.evaluate(module, *(value.clone() for value in inputs))
        return
    result = evaluator.evaluate(module, *(value.clone() for value in inputs))
    check_value(module, result, inputs)
