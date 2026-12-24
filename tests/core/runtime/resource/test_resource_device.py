"""Checkpoint loading preserves cached values, stored dtypes, and caller-authored indexes."""

from __future__ import annotations

import weakref

import pytest
import torch
from safetensors.torch import save_file

from tilefoundry import runtime


def _unsharded(directory, tensors) -> str:
    """A checkpoint directory of one ``model.safetensors`` and no index file."""
    save_file(tensors, str(directory / "model.safetensors"))
    return str(directory)


def test_safetensors_retains_until_release(tmp_path):
    ckpt = _unsharded(tmp_path, {"w": torch.ones(4)})
    resource = runtime.SafetensorsResource(ckpt, device="cpu")
    held = resource.load("w")
    original = weakref.ref(held)
    del held
    assert original() is not None
    held = resource.load("w")
    assert held is original()

    resource.release("w")
    resource.release("w")
    fresh = resource.load("w")
    assert fresh is not held
    assert torch.equal(fresh, held)


def test_an_index_the_caller_wrote_is_left_alone() -> None:
    """A caller naming a device is naming it; nothing here second-guesses that."""
    assert runtime.resolved_device("cuda:3") == "cuda:3"
    assert runtime.resolved_device("cpu") == "cpu"


def test_a_directory_with_one_shard_and_no_index_is_read(tmp_path) -> None:
    """A published checkpoint that was never sharded is read as it is."""
    ckpt = _unsharded(tmp_path, {"model.norm.weight": torch.ones(4)})
    calls = 0

    def convert(value):
        nonlocal calls
        calls += 1
        return value * 2

    store = runtime.SafetensorsResource(
        ckpt, device="cpu",
        alias={"model.gamma": runtime.Preprocessed(runtime.Absolute("model.norm.weight"), convert)},
    )
    scoped = store.subtree("model")
    converted = scoped.load("gamma")
    assert torch.equal(converted, torch.full((4,), 2.0))
    assert store.load("model.gamma") is converted
    assert calls == 1
    assert torch.equal(scoped.load("norm.weight"), torch.ones(4))

    store.release("model.gamma")
    assert scoped.load("gamma") is not converted
    assert calls == 2


def test_a_directory_with_neither_says_so(tmp_path) -> None:
    """The report names what is missing, not just the index it looked for first."""
    with pytest.raises(FileNotFoundError, match="neither"):
        runtime.SafetensorsResource(str(tmp_path), device="cpu").load("anything")


def test_the_stored_dtype_is_what_comes_back(tmp_path) -> None:
    """Every read preserves the checkpoint's dtype, including a subtree view."""
    ckpt = _unsharded(
        tmp_path,
        {
            "w": torch.ones(4, dtype=torch.bfloat16),
            "nested.w": torch.ones(4, dtype=torch.bfloat16),
        },
    )

    assert runtime.SafetensorsResource(ckpt, device="cpu").load("w").dtype is torch.bfloat16
    read = runtime.SafetensorsResource(ckpt, device="cpu")
    assert read.load("w").dtype is torch.bfloat16
    assert read.subtree("nested").load("w").dtype is torch.bfloat16


def test_preprocessed_rejects_a_group_at_construction() -> None:
    """No existing M1 workflow constructs the public invalid one-to-many form."""
    with pytest.raises(TypeError, match="converter"):
        runtime.Preprocessed(("a", "b"), lambda value: value)


def test_preprocessed_cannot_name_a_subtree_segment() -> None:
    """M2 validates leaf preprocessing, so this public invalid segment needs coverage here."""
    resource = runtime.SafetensorsResource(
        "unused",
        device="cpu",
        alias={
            "layer": runtime.Preprocessed("model.layers.0", lambda value: value),
        },
    )

    with pytest.raises(TypeError, match="path, not a tensor"):
        resource.subtree("layer")
