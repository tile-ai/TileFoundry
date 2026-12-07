"""Sync cases for the units that reach a scope: work they leave undone, barriers they meet at."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.core._corpus import case
from tests.nvidia.cuda.analysis.sync_cases import FIXTURES, SyncCase, _planned
from tilefoundry import analysis
from tilefoundry.ir import tir
from tilefoundry_nvidia.cuda import analysis as cuda_analysis

REACH = FIXTURES / "analysis/sync_reach.py"
CTAS = FIXTURES / "analysis/sync_reach_ctas.py"
CALLS = FIXTURES / "analysis/sync_reach_calls.py"
CHOICE = FIXTURES / "analysis/sync_barrier_choice.py"
SYNCTHREADS, BAR_SYNC, SYNCWARP = (
    tir.sync.SyncBarrier.SYNCTHREADS,
    tir.sync.SyncBarrier.BAR_SYNC,
    tir.sync.SyncBarrier.SYNCWARP,
)


def _barriers(state):
    """Each barrier planned for the entry, as its kind and the run of threads it counts."""
    _function, attached = _planned(state)
    found = []
    for _owner, tagged in attached:
        for _tag, steps in tagged:
            for step in steps:
                if step.kind is cuda_analysis.StepKind.BARRIER:
                    run = tir.sync.sync_scope(step.mesh)
                    found.append((tir.sync.classify(step.mesh), run.base, run.count))
    return found


@case
class CopyInReach(SyncCase):
    """Threads 0 to 31 reach the copy's slice of the 128 threads declared in ``threads[0:64]``."""

    path: Path = REACH
    name: str | None = "CopyInReach"

    def guard(self, state, problems):
        _planned(state)


@case
class CopyOutsideReach(SyncCase):
    """No thread that reaches ``threads[0:64]`` executes a copy on threads 64 to 95."""

    path: Path = REACH
    name: str | None = "CopyOutsideReach"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match=r"Copy leaves 1 share\(s\) of operand 0 to no thread"):
            _planned(state)


@case
class CalleeOutsideCaller(SyncCase):
    """The threads that reach a callee are those that reach its call site."""

    path: Path = REACH
    name: str | None = "CalleeOutsideCaller"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match="the threads that execute it through put do not reach them"):
            _planned(state)


@case
class LongCallChain(SyncCase):
    """Threads 0 to 31 reach the copy through all 19 calls to it."""

    path: Path = CALLS
    name: str | None = "LongCallChain"

    def guard(self, state, problems):
        _planned(state)


@case
class StagedOutsideReach(SyncCase):
    """Issued ahead, the copy still runs on thread 64 only, outside the loop's threads 0 to 63."""

    path: Path = REACH
    name: str | None = "StagedOutsideReach"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match=r"CopyAsync leaves 1 share\(s\) of operand 0 to no thread"):
            _planned(state)


@case
class CtaFillInReach(SyncCase):
    """CTAs 0 and 1 reach the fill of the tile that varies over them."""

    path: Path = CTAS
    name: str | None = "FillInReach"

    def guard(self, state, problems):
        _planned(state)


@case
class CtaFillOutsideReach(SyncCase):
    """Only CTA 1 reaches the fill, so CTA 0's copy of the tile is never zeroed."""

    path: Path = CTAS
    name: str | None = "FillOutsideReach"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match=r"Fill leaves 1 share\(s\) of operand 0 to no cta"):
            _planned(state)


@case
class CtaFillInManyCtas(SyncCase):
    """All but the last of more CTAs than can be listed reach the fill of the tile over them."""

    path: Path = CTAS
    name: str | None = "FillInManyCtas"

    def guard(self, state, problems):
        _planned(state)


@case
class CtaFillOutsideManyCtas(SyncCase):
    """Of as many CTAs, CTA 0 alone never reaches the fill, so its copy is never zeroed."""

    path: Path = CTAS
    name: str | None = "FillOutsideManyCtas"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match=r"Fill leaves 1 share\(s\) of operand 0 to no cta"):
            _planned(state)


@case
class BarrierInSlice(SyncCase):
    """Only the first warp reaches, so the barrier is ``__syncwarp`` on the slice, not the CTA's."""

    path: Path = CHOICE
    name: str | None = "InSlice"

    def guard(self, state, problems):
        assert _barriers(state) == [(SYNCWARP, 0, 32)]


@case
class BarrierInCallee(SyncCase):
    """No barrier in the callee orders its threads when only the first warp calls it."""

    path: Path = CHOICE
    name: str | None = "InCallee"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match="no barrier around here orders Copy before Copy through stage"):
            _planned(state)


@case
class BarrierAcrossWarps(SyncCase):
    """``__syncwarp`` on 32 threads is one barrier per warp; threads 16 and 48 need the CTA's."""

    path: Path = CHOICE
    name: str | None = "LanesCross"

    def guard(self, state, problems):
        assert _barriers(state) == [(SYNCTHREADS, 0, 128)]


@case
class BarrierPerDependency(SyncCase):
    """``bar.sync`` on the 64-thread mesh orders 16 before 48 but not 80, so the CTA's follows."""

    path: Path = CHOICE
    name: str | None = "TwoWriters"

    def guard(self, state, problems):
        assert _barriers(state) == [(BAR_SYNC, 0, 64), (SYNCTHREADS, 0, 128)]


@case
class BarrierOneNamed(SyncCase):
    """A one-thread mesh that every thread runs leaves no thread alone: the barrier is kept."""

    path: Path = CHOICE
    name: str | None = "OneNamed"

    def guard(self, state, problems):
        assert _barriers(state) == [(SYNCTHREADS, 0, 128)]


@case
class BarrierWarpPartlyReached(SyncCase):
    """Threads 48 to 63 never reach ``__syncwarp`` on 32 lanes, so no barrier fits."""

    path: Path = CHOICE
    name: str | None = "WarpPartlyReached"

    def guard(self, state, problems):
        with pytest.raises(analysis.Error, match="no barrier around here orders Copy before Copy"):
            _planned(state)
