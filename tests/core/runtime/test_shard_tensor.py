"""What a ShardTensor takes from a DTensor, and the Tensor that an entry gets for it."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import Partial, Replicate, Shard

import tilefoundry
from tilefoundry import codegen, core
from tilefoundry.ir import expr, types

S = expr.DimVar("S", 1, 100)
CARD = types.Placement({"gpu": 0})


def dtensor(cards, placements, shape, local):
    """The fields of a DTensor that ``from_dtensor`` reads, without a process group."""
    return SimpleNamespace(
        placements=placements,
        shape=torch.Size(shape),
        dtype=torch.float32,
        to_local=lambda: local,
        device_mesh=SimpleNamespace(mesh=torch.tensor(cards), mesh_dim_names=None, get_rank=lambda: 0),
    )


def rows(distance: int) -> tilefoundry.ShardTensor:
    """Card 0 of two holds the first two rows of four."""
    return tilefoundry.ShardTensor.from_dtensor(
        dtensor([0, 1], (Shard(0),), (4, 2), torch.zeros(2, 2)), strides=(distance,)
    )


def param(name: str, strides, shape=(4, 2), modes=(2, 2, 2)) -> codegen.TensorSignature:
    mesh = types.Mesh((types.Topology("gpu", 2),), types.Layout((2,), (1,)))
    layout = types.ShardLayout(types.Layout(modes, strides), (types.Split(0),), mesh)
    return codegen.TensorSignature(name, types.TensorType(shape, expr.DType.f32, layout, expr.StorageKind.GMEM))


def arguments(params, values) -> tuple:
    return core.as_arguments(params, values, CARD)


def test_only_open_strides_follow_the_tensor() -> None:
    """The type fixes the distance over the rows and leaves the one over the columns open."""
    value = tilefoundry.ShardTensor.from_dtensor(
        dtensor([[0, 1], [2, 3]], (Shard(0), Shard(1)), (4, 6), torch.zeros(2, 3)), strides=(2**35, 100)
    )
    layout = replace(value.type.layout, layout=types.Layout((2, 2, 2, 3), (2**35, 3, S, 1)))
    declared = codegen.TensorSignature("a", replace(value.type, layout=layout))
    tensor, stride = arguments([declared], [value])
    assert (tuple(tensor.shape), tensor.stride(), stride) == ((2, 3), (3, 1), 100)


def test_extent_that_is_a_stride_is_not_passed_again() -> None:
    value = tilefoundry.ShardTensor.from_dtensor(
        dtensor([0, 1], (Shard(0),), (2, 50), torch.zeros(1, 50)), strides=(50,)
    )
    (tensor,) = arguments([param("a", (S, 1), (2, S), (2, S))], [value])
    assert tuple(tensor.shape) == (1, 50)


@pytest.mark.parametrize(
    ("placements", "shape", "local", "cards", "strides", "message"),
    [
        ((Shard(0),), (4, 2), torch.zeros(2, 2), [0, 1], (1, 2), "2 strides for 1 placements"),
        ((Replicate(),), (4, 2), torch.zeros(4, 2), [0, 1], (1,), "its stride is 0"),
        ((Partial(),), (4, 2), torch.zeros(4, 2), [0, 1], (0,), "neither Shard nor Replicate"),
        ((Shard(0),), (5, 2), torch.zeros(3, 2), [0, 1], (9,), "not divisible"),
        ((Shard(0),), (4, 2), torch.zeros(2, 2).T, [0, 1], (9,), "not a contiguous"),
        ((Shard(0),), (4, 2), torch.zeros(2, 2), [2, 3], (9,), "not ranks 0 to 1"),
        ((Shard(0), Shard(1)), (4, 2), torch.zeros(2, 1), [[0, 1], [3, 2]], (9, 8), "at constant steps"),
    ],
)
def test_from_dtensor_refuses(placements, shape, local, cards, strides, message) -> None:
    with pytest.raises(ValueError, match=message):
        tilefoundry.ShardTensor.from_dtensor(dtensor(cards, placements, shape, local), strides=strides)


@pytest.mark.parametrize(
    ("params", "values", "message"),
    [
        ([param("a", (S, 2, 1))], [rows(500)], "'S' was declared over"),
        ([param("a", (S, 2, 1)), param("b", (S, 2, 1))], [rows(50), rows(51)], "is 51, not 50"),
        ([param("a", (0, 2, 1))], [rows(50)], "is 50, not 0"),
        ([param("a", (S, 1, 2))], [rows(50)], "parameter 'a' is"),
        ([param("a", (S, 1), (8,), (2, 4))], [rows(50)], "parameter 'a' is"),
        (
            [param("a", (S, 2, 1))],
            [tilefoundry.ShardTensor(rows(50).type, torch.zeros(4, 2))],
            "takes a local view",
        ),
        ([param("a", (S, 2, 1))], [torch.zeros(2, 2)], "must be a ShardTensor"),
    ],
)
def test_entry_refuses_other_distribution(params, values, message) -> None:
    with pytest.raises(ValueError, match=message):
        arguments(params, values)
