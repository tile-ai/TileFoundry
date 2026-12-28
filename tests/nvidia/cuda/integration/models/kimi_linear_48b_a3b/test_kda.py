"""The Kimi Delta Attention reference gate and published layer taxonomy."""

from __future__ import annotations

import re

import pytest

from tests.nvidia.cuda.models.corpus import CorpusError
from tests.nvidia.cuda.models.kimi_linear_48b_a3b import case, reference
from tests.nvidia.cuda.models.kimi_linear_48b_a3b.reference import KDA_HEAD_DIM

CONFIG = reference.CONFIG


MINIMUM_LAYERS = (0, 3)


def _is_dense_layer(layer_idx: int) -> bool:
    """Whether 0-based *layer_idx* uses a dense MLP rather than the MoE."""
    return layer_idx < CONFIG.first_k_dense_replace


def test_kda_reference_is_blocked_and_the_gate_holds_it():
    """The blocked corpus gate accepts the recorded reference failure."""
    def fails_as_recorded():
        raise AssertionError(reference.KDA_BLOCK_REASON)

    gate = case.CASE.reference.gate
    assert gate.blocked
    with pytest.raises(AssertionError, match=re.escape(reference.KDA_BLOCK_REASON)):
        gate.hold(
            fails_as_recorded,
            expect=AssertionError,
            label="kda",
        )


def test_a_block_for_another_reason_would_not_be_accepted():
    """The gate rejects a failure that is not the one it records.

    This is what stops the block from becoming a catch-all: if KDA later broke for
    an unrelated reason, the gate must complain rather than report the recorded
    limit.
    """
    gate = case.CASE.reference.gate

    def fails_differently():
        raise AssertionError("something else entirely")

    with pytest.raises(CorpusError):
        gate.hold(fails_differently, expect=AssertionError, label="kda")


def test_layer_taxonomy_is_one_based():
    """The published layer lists are 1-based, and the minimum model reflects it.

    Recorded as a test because the config contradicts the natural reading: layer 0
    is KDA and layer 3 is the first MLA layer, and with `first_k_dense_replace: 1`
    layer 0 is the only one with a dense MLP. A two-layer minimum of layers 0 and 1
    would therefore contain two KDA layers and no MLA one.

    Asked of `KimiLinearConfig.is_kda_layer` -- the checkpoint's own method, from
    the config class vendored into `model.py` -- rather than of a reimplementation
    of it, so what is checked is the published reading of the published lists.
    """
    assert CONFIG.model_type == "kimi_linear"
    assert KDA_HEAD_DIM == 128 != CONFIG.hidden_size // CONFIG.num_attention_heads

    assert CONFIG.is_kda_layer(0)
    assert CONFIG.is_kda_layer(1)
    assert CONFIG.is_kda_layer(2)
    assert not CONFIG.is_kda_layer(3)

    assert _is_dense_layer(0)
    assert not _is_dense_layer(1)

    kda, mla = MINIMUM_LAYERS
    assert CONFIG.is_kda_layer(kda) and _is_dense_layer(kda)
    assert not CONFIG.is_kda_layer(mla) and not _is_dense_layer(mla)
