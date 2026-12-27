"""Sync cases for where the CUDA lowering emits the attached steps, and what it needs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.core._corpus import case
from tests.nvidia.cuda.analysis.sync_cases import FIXTURES, GEMM, SyncCase, _analyzed
from tests.nvidia.cuda.schedule._support import _RetainedStatements
from tilefoundry import analysis
from tilefoundry.ir import core, expr, tir, types, utils
from tilefoundry.ir.tir import memory
from tilefoundry.passes import transforms
from tilefoundry.schedule import finalize
from tilefoundry_nvidia.cuda.ir.tir import memory as tir_memory
from tilefoundry_nvidia.cuda.ir.tir import nn, sync


def _lowered(module):
    """The retained statements of the entry the analysed *module* lowers to."""
    result = _analyzed(module)
    lowered = _RetainedStatements()
    lowered.visit(finalize(result).lookup(result.function.name).body)
    return lowered


def _operations(module):
    return [type(op) for op in _lowered(module).operations]


class _Issuers(core.StmtVisitor[None]):
    """Each operation of a lowered body with the mesh of the innermost scope around it."""

    def __init__(self):
        self.meshes = []
        self.issued = []

    def visit_MeshScope(self, stmt, ctx=None):
        self.meshes.append(stmt.mesh)
        self.visit(stmt.body)
        self.meshes.pop()

    def visit_Evaluate(self, stmt, ctx=None):
        self.issued.append((stmt.callable, self.meshes[-1] if self.meshes else None))


def _loop_operations(module):
    """The operations in the body of the lowered entry's only loop."""
    (loop,) = _lowered(module).loops
    body = _RetainedStatements()
    body.visit(loop.body)
    return body.operations


@case
class RowWindows(SyncCase):
    """A commit, a wait and a barrier between each thread's row copy and the column reads."""

    path: Path = FIXTURES / "passes/sync_row_windows.py"

    def guard(self, state, problems):
        operations = _operations(state)
        start = operations.index(tir.async_copy.CopyAsync)
        end = operations.index(memory.Copy, start)
        assert operations[start + 1 : end] == [tir.async_copy.CpAsyncCommit, tir.async_copy.CpAsyncWait, tir.sync.Sync]


@case
class SyncCurrentSlice(SyncCase):
    """The scope a sliced ``with`` binds is a legal sync mesh: a bar.sync on its 256 threads."""

    path: Path = FIXTURES / "ops/sync_current_slice.py"
    name: str | None = "SyncCurrentSlice"

    def guard(self, state, problems):
        sliced = [
            op.mesh
            for op in _lowered(state).operations
            if isinstance(op, tir.sync.Sync) and op.mesh.names[0] == "group"
        ]
        assert sliced
        for mesh in sliced:
            scope = tir.sync.sync_scope(mesh)
            assert tir.sync.classify(mesh) is tir.sync.SyncBarrier.BAR_SYNC
            assert (scope.base, scope.count) == (128, 256)


@case
class LaneRows(SyncCase):
    """Each lane writes and reads back only its own row, so its loop gets no barrier."""

    path: Path = FIXTURES / "passes/sync_lane_rows.py"

    def guard(self, state, problems):
        operations = _operations(state)
        assert memory.Copy in operations
        assert tir.sync.Sync not in operations


@case
class TmaLoadsBeforeWgmma(SyncCase):
    """A TMA load is done when it returns, so a barrier suffices before the WGMMA reads it.

    The warp publishes its plain copy into the load's global source with a global proxy
    fence and meets before the load. The barrier at the loop head keeps the next loads
    behind the last iteration's read.
    """

    path: Path = FIXTURES / "schedule/hir/wgmma_a_k_major.py"

    def guard(self, state, problems):
        kinds = [
            (type(op), op.storage) if isinstance(op, sync.FenceProxyAsync) else type(op)
            for op in _loop_operations(state)
            if isinstance(op, (tir.sync.Sync, sync.FenceProxyAsync, tir_memory.CopyAsyncTensorTx, nn.TiledMma))
        ]
        first = kinds.index(nn.TiledMma)
        assert kinds[: first + 1] == [
            tir.sync.Sync,
            (sync.FenceProxyAsync, expr.StorageKind.GMEM),
            tir.sync.Sync,
            tir_memory.CopyAsyncTensorTx,
            tir_memory.CopyAsyncTensorTx,
            tir.sync.Sync,
            nn.TiledMma,
        ]


@case
class TmaStoreAfterPlainWrites(SyncCase):
    """A TMA store follows plain writes to both of its ends, each published to the async proxy.

    The kernel zeroes the output first, so a global proxy fence and a barrier follow the fill.
    The epilogue's plain copy into the staging tile takes a shared proxy fence and a barrier
    before the store reads the tile.
    """

    path: Path = FIXTURES / "schedule/hir/gemm_8192x17408x5120_tma_store.py"

    def guard(self, state, problems):
        kinds = [
            (type(op), op.storage) if isinstance(op, sync.FenceProxyAsync) else type(op)
            for op in _lowered(state).operations
            if isinstance(op, (memory.Fill, memory.Copy, sync.FenceProxyAsync, tir.sync.Sync, tir_memory.CopyAsyncTensorStore))
        ]
        fill = kinds.index(memory.Fill)
        assert kinds[fill : fill + 3] == [memory.Fill, (sync.FenceProxyAsync, expr.StorageKind.GMEM), tir.sync.Sync]
        store = kinds.index(tir_memory.CopyAsyncTensorStore)
        assert kinds[store - 3 : store] == [memory.Copy, (sync.FenceProxyAsync, None), tir.sync.Sync]


@case
class TmaStoreBetweenReads(SyncCase):
    """Plain accesses to a global tile are published before a TMA store overwrites it.

    They take a global proxy fence and a barrier before the store; the read after
    the store takes a barrier alone.
    """

    path: Path = FIXTURES / "passes/sync_tma_store_between_reads.py"

    def guard(self, state, problems):
        kinds = [
            (type(op), op.storage) if isinstance(op, sync.FenceProxyAsync) else type(op)
            for op in _lowered(state).operations
            if isinstance(op, (memory.Copy, sync.FenceProxyAsync, tir.sync.Sync, tir_memory.CopyAsyncTensorStore))
        ]
        store = kinds.index(tir_memory.CopyAsyncTensorStore)
        assert kinds[store - 2 : store + 3] == [
            (sync.FenceProxyAsync, expr.StorageKind.GMEM),
            tir.sync.Sync,
            tir_memory.CopyAsyncTensorStore,
            tir.sync.Sync,
            memory.Copy,
        ]


@case
class CarryCopies(SyncCase):
    """The back edge copies each ring stage into its carried slot after one barrier.

    The copies read what a loader thread's TMA wrote and overwrite what the WGMMA read.
    """

    path: Path = FIXTURES / "passes/sync_carry_copies.py"

    def guard(self, state, problems):
        kinds = [
            type(op) for op in _loop_operations(state) if isinstance(op, (tir.sync.Sync, memory.Copy, nn.TiledMma))
        ]
        first = kinds.index(memory.Copy)
        assert kinds[first - 2 :] == [nn.TiledMma, tir.sync.Sync, memory.Copy, memory.Copy]


@case
class WgmmaRegisterOperand(SyncCase):
    """The RS WGMMA over K = 64 issues four times, each after its own ``wgmma_fence``.

    The copy of A before it in the loop body waits for the last iteration's group.
    """

    path: Path = FIXTURES / "analysis/sync_wgmma_rs.py"

    def guard(self, state, problems):
        operations = _operations(state)
        start = operations.index(sync.WgmmaFence)
        assert operations[start - 3 : start] == [sync.WgmmaCommitGroup, sync.WgmmaWaitGroup, memory.Copy]
        assert operations[start : start + 10] == [sync.WgmmaFence, nn.TiledMma] * 4 + [
            sync.WgmmaCommitGroup,
            sync.WgmmaWaitGroup,
        ]


class _Wgmmas(_Issuers):
    """``_Issuers`` that keeps each ``TiledMma`` statement with the mesh of the scope around it."""

    def __init__(self):
        super().__init__()
        self.wgmmas = []

    def visit_Evaluate(self, stmt, ctx=None):
        super().visit_Evaluate(stmt, ctx)
        if isinstance(stmt.callable, nn.TiledMma):
            self.wgmmas.append((stmt, self.meshes[-1]))


def _every_group_issues(module, first):
    """Each WGMMA issues on the 256 threads from *first*, its accumulator Varying per group."""
    result = _analyzed(module)
    found = _Wgmmas()
    found.visit(finalize(result).lookup(result.function.name).body)
    assert found.wgmmas
    for stmt, mesh in found.wgmmas:
        assert tuple(utils.first_unit_ids(mesh)) == (first,)
        assert types.size(mesh.layout) == 256
        acc = stmt.args[0].type.layout
        assert acc.mesh == mesh
        assert isinstance(acc.attrs[0], types.Varying)


@case
class EveryGroupIssuesShifted(SyncCase):
    """Both warpgroups of threads 128 to 383 issue, each on its own accumulator."""

    path: Path = FIXTURES / "passes/wgmma_shifted_groups.py"

    def guard(self, state, problems):
        _every_group_issues(state, 128)


@case
class EveryGroupIssuesAtZero(SyncCase):
    """The same WGMMA from thread 0, the control for ``EveryGroupIssuesShifted``."""

    path: Path = FIXTURES / "schedule/hir/wgmma_b_mn_major_grouped_n64.py"

    def guard(self, state, problems):
        _every_group_issues(state, 0)


@case
class OneThreadCpAsync(SyncCase):
    """One thread's read of its own ``cp.async`` row takes a commit and a wait, and no barrier."""

    path: Path = FIXTURES / "analysis/sync_one_thread_cp_async.py"

    def guard(self, state, problems):
        operations = _operations(state)
        start = operations.index(tir.async_copy.CopyAsync)
        assert operations[start : start + 4] == [
            tir.async_copy.CopyAsync,
            tir.async_copy.CpAsyncCommit,
            tir.async_copy.CpAsyncWait,
            memory.Copy,
        ]
        assert tir.sync.Sync not in operations


@case
class OneWriterRow(SyncCase):
    """One thread lands each row through ``cp.async`` and every thread reads it.

    The commit and the wait run over the whole mesh, which holds the writer, before the barrier.
    """

    path: Path = FIXTURES / "schedule/hir/staged_nested.py"

    def guard(self, state, problems):
        result = _analyzed(state)
        issuers = _Issuers()
        issuers.visit(finalize(result).lookup(result.function.name).body)
        kinds = (
            tir.async_copy.CopyAsync,
            tir.async_copy.CpAsyncCommit,
            tir.async_copy.CpAsyncWait,
            tir.sync.Sync,
            memory.Copy,
        )
        issued = [(type(op), mesh) for op, mesh in issuers.issued if isinstance(op, kinds)]
        start = [kind for kind, _ in issued].index(tir.async_copy.CopyAsync)
        assert [kind for kind, _ in issued[start : start + 5]] == list(kinds)
        (_, writer), (_, commit), (_, wait) = issued[start : start + 3]
        assert isinstance(writer.layout, types.ComposedLayout)
        assert types.size(types.get(types.plain_layout(writer.layout), 0)) == 1
        assert commit == wait and types.size(types.get(types.plain_layout(wait.layout), 0)) == wait.topologies[0].size


@case
class OneWriterFill(SyncCase):
    """Lowering fills unsplit shared memory from one thread, and the family accepts it for that.

    Both take the writer from ``transfer_meshes``. Without its one-thread slice every
    thread of the half fills the whole tile, and the family refuses the program.
    """

    path: Path = FIXTURES / "schedule/hir/mesh_zeros_submesh.py"

    def guard(self, state, problems):
        result = _analyzed(state)
        issuers = _Issuers()
        issuers.visit(finalize(result).lookup(result.function.name).body)
        (writer,) = [mesh for op, mesh in issuers.issued if isinstance(op, memory.Fill)]
        assert isinstance(writer.layout, types.ComposedLayout)
        assert types.size(types.get(types.plain_layout(writer.layout), 0)) == 1
        everyone = patch(
            "tilefoundry.passes.transforms.convert_hir_to_tir.first_thread", lambda enclosing, topologies: None
        )
        with everyone, pytest.raises(analysis.Error, match="two threads that execute Fill tensor write one shared"):
            _analyzed(self.load())


@case
class TwoGroups(SyncCase):
    """Each group's commit and wait reach the TIR, then the barrier, before the copy."""

    path: Path = FIXTURES / "analysis/sync_two_groups.py"

    def guard(self, state, problems):
        operations = _operations(state)
        start = operations.index(nn.TiledMma) + 1
        assert operations[start : start + 6] == [
            tir.async_copy.CpAsyncCommit,
            sync.WgmmaCommitGroup,
            tir.async_copy.CpAsyncWait,
            sync.WgmmaWaitGroup,
            tir.sync.Sync,
            memory.Copy,
        ]


class _Placed(_Issuers):
    """``_Issuers`` that also records whether each operation sits inside an ``If``."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.guarded = []

    def visit_If(self, stmt, ctx=None):
        self.depth += 1
        self.visit(stmt.then_body)
        self.visit(stmt.else_body)
        self.depth -= 1

    def visit_Evaluate(self, stmt, ctx=None):
        super().visit_Evaluate(stmt, ctx)
        self.guarded.append(self.depth > 0)


def _staged(module):
    """Each copy, commit, wait, barrier, read and MMA of the entry, with its mesh and guard."""
    result = _analyzed(module)
    placed = _Placed()
    placed.visit(finalize(result).lookup(result.function.name).body)
    kinds = (
        tir.async_copy.CopyAsync,
        tir.async_copy.CpAsyncCommit,
        tir.async_copy.CpAsyncWait,
        tir.sync.Sync,
        memory.Copy,
        nn.TiledMma,
    )
    return [
        (op, mesh, guarded)
        for (op, mesh), guarded in zip(placed.issued, placed.guarded, strict=True)
        if isinstance(op, kinds)
    ]


_STEADY = [
    tir.async_copy.CpAsyncWait,
    tir.sync.Sync,
    memory.Copy,
    memory.Copy,
    tir.async_copy.CopyAsync,
    tir.async_copy.CopyAsync,
    tir.async_copy.CpAsyncCommit,
    nn.TiledMma,
]


@case
class StagedCopiesAhead(SyncCase):
    """Four K slices through three-slot rings: the copies run two slices ahead.

    Before the loop, slices 0 and 1 issue and each commits one group. In the loop, slice k's
    reads follow a wait for all but the newest group and a barrier over the warp; then slice
    k + 2's copies issue when it exists, and one group commits whether or not they did. The
    copies stay in their row and column regions; the rest runs over the whole warp.
    """

    path: Path = FIXTURES / "passes/sync_staged_ahead.py"
    name: str | None = "FourSlices"

    def guard(self, state, problems):
        staged = _staged(state)
        kinds = [type(op) for op, _, _ in staged]
        copy, commit = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncCommit
        assert kinds[:14] == [copy, copy, commit] * 2 + _STEADY
        (wait, _, _) = staged[6]
        assert wait.n == 1
        warp = staged[6][1]
        assert warp.names == ("warp", "lane")
        assert all(mesh == warp for op, mesh, _ in staged[6:14] if not isinstance(op, copy))
        assert all(mesh != warp for op, mesh, _ in staged[:14] if isinstance(op, copy))
        assert [guarded for _, _, guarded in staged[:14]] == [False] * 10 + [True, True, False, False]


def _four_warps_ahead(module):
    """``StagedCopiesAhead``'s order up to the first MMA, with a barrier over all 128 threads."""
    staged = _staged(module)
    kinds = [type(op) for op, _, _ in staged]
    copy, commit = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncCommit
    assert kinds[:14] == [copy, copy, commit] * 2 + _STEADY
    assert staged[6][0].n == 1
    assert tir.sync.classify(staged[7][0].mesh) is tir.sync.SyncBarrier.SYNCTHREADS
    assert [guarded for _, _, guarded in staged[:14]] == [False] * 10 + [True, True, False, False]


@case
class StagedCopiesAheadFourWarps(SyncCase):
    """Four warps keep the order of ``FourSlices``; the barrier before each read spans the CTA."""

    path: Path = FIXTURES / "passes/sync_staged_ahead.py"
    name: str | None = "FourWarps"

    def guard(self, state, problems):
        _four_warps_ahead(state)


@case
class StagedCopiesAheadMixedSlots(SyncCase):
    """Rings of four and three slots run as far ahead as the smaller allows."""

    path: Path = FIXTURES / "passes/sync_staged_ahead.py"
    name: str | None = "MixedSlots"

    def guard(self, state, problems):
        _four_warps_ahead(state)


@case
class StagedCopiesAheadOneSlice(SyncCase):
    """One K slice: the second batch before the loop and the batch in it commit empty groups."""

    path: Path = FIXTURES / "passes/sync_staged_ahead.py"
    name: str | None = "OneSlice"

    def guard(self, state, problems):
        kinds = [type(op) for op, _, _ in _staged(state)]
        copy, commit = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncCommit
        assert kinds[:12] == [copy, copy, commit, commit] + _STEADY


def _kept(module, copies=1):
    """The rows' *copies* copies stay in the outer loop, each followed by a wait for every group.

    Returns that loop's body.
    """
    lowered = _lowered(module)
    body = _RetainedStatements()
    body.visit(lowered.loops[0].body)
    copy, wait = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncWait
    kinds = [type(op) for op in body.operations]
    assert [type(op) for op in lowered.operations].count(copy) == kinds.count(copy) == copies
    at = [index for index, kind in enumerate(kinds) if kind is copy]
    assert all(wait in kinds[start:end] for start, end in zip(at, [*at[1:], len(kinds)], strict=True))
    assert all(op.n == 0 for op in lowered.operations if isinstance(op, wait))
    return body


@case
class StagedRowsAhead(SyncCase):
    """The control for the cases below: the same rows run two iterations ahead."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "RowsAhead"

    def guard(self, state, problems):
        waits = [op for op, _, _ in _staged(state) if isinstance(op, tir.async_copy.CpAsyncWait)]
        assert [wait.n for wait in waits] == [1]


@case
class StagedWrittenAfterCopy(SyncCase):
    """An ordinary write over the copied row still runs ahead, after a wait for the row's group."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "WrittenAfterCopy"

    def guard(self, state, problems):
        staged = _staged(state)
        kinds = [type(op) for op, _, _ in staged]
        copy, commit = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncCommit
        wait = tir.async_copy.CpAsyncWait
        assert kinds[:9] == [copy, commit, copy, commit, wait, memory.Copy, memory.Copy, copy, commit]
        assert staged[4][0].n == 1


@case
class StagedSharedSeed(SyncCase):
    """The warp syncs between reading a row placed on the ring and the first copy into the ring."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "SharedSeed"

    def guard(self, state, problems):
        staged = _staged(state)
        kinds = [type(op) for op, _, _ in staged]
        first = kinds.index(tir.async_copy.CopyAsync)
        assert kinds[first - 2 : first] == [memory.Copy, tir.sync.Sync]
        waits = [op for op, _, _ in staged if isinstance(op, tir.async_copy.CpAsyncWait)]
        assert [wait.n for wait in waits] == [1]


@case
class StagedReadInSlice(SyncCase):
    """A read of the ring in one thread's region keeps every copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "ReadInSlice"

    def guard(self, state, problems):
        _kept(state)


@case
class StagedSourceInLoop(SyncCase):
    """A row the loop takes outside the copy's region keeps every copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "SourceInLoop"

    def guard(self, state, problems):
        _kept(state)


@case
class StagedCopyInInnerLoop(SyncCase):
    """A copy in a loop inside its region stays in that loop."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "CopyInInnerLoop"

    def guard(self, state, problems):
        inner = []
        for loop in _kept(state).loops:
            body = _RetainedStatements()
            body.visit(loop.body)
            inner += [op for op in body.operations if isinstance(op, tir.async_copy.CopyAsync)]
        assert len(inner) == 1


@case
class StagedTwoCopiesOneRing(SyncCase):
    """Two copies into one ring keep every copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "TwoCopiesOneRing"

    def guard(self, state, problems):
        _kept(state, copies=2)


@case
class StagedWrittenBeforeCopy(SyncCase):
    """An ordinary copy into the ring before the staged one keeps that copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "WrittenBeforeCopy"

    def guard(self, state, problems):
        _kept(state)


def _rows_ahead(module):
    """The row runs two iterations ahead and each read follows a wait for one group less than all.

    Returns the kind and thread run of the barrier between that wait and the read.
    """
    staged = _staged(module)
    kinds = [type(op) for op, _, _ in staged]
    copy, commit = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncCommit
    wait = tir.async_copy.CpAsyncWait
    assert kinds[:9] == [copy, commit, copy, commit, wait, tir.sync.Sync, memory.Copy, copy, commit]
    assert staged[4][0].n == 1
    scope = tir.sync.sync_scope(staged[5][0].mesh)
    return tir.sync.classify(staged[5][0].mesh), scope.base, scope.count


@case
class StagedTwoWarps(SyncCase):
    """A CTA of two warps runs the row ahead, with a barrier over both warps before each read."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "TwoWarps"

    def guard(self, state, problems):
        assert _rows_ahead(state) == (tir.sync.SyncBarrier.SYNCTHREADS, 0, 64)


@case
class StagedHalfOfFourWarps(SyncCase):
    """A loop on warps 0 and 1 of four runs ahead, its barrier a named one over those 64 threads."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "HalfOfFourWarps"

    def guard(self, state, problems):
        assert _rows_ahead(state) == (tir.sync.SyncBarrier.BAR_SYNC, 0, 64)


@case
class StagedWgmmaReadsRings(SyncCase):
    """Four warps whose WGMMA reads the rings keep both copies in place and wait for all groups."""

    path: Path = FIXTURES / "passes/sync_staged_async_proxy.py"
    name: str | None = "WgmmaReadsRings"

    def guard(self, state, problems):
        lowered = _lowered(state)
        (loop,) = lowered.loops
        body = _RetainedStatements()
        body.visit(loop.body)
        copy, wait = tir.async_copy.CopyAsync, tir.async_copy.CpAsyncWait
        assert [type(op) for op in body.operations].count(copy) == 2
        assert [type(op) for op in lowered.operations].count(copy) == 2
        assert all(op.n == 0 for op in lowered.operations if isinstance(op, wait))


@case
class StagedTensorMapWrittenAfterCopy(SyncCase):
    """A tensor map load, on the async proxy, over the copied row keeps the copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_async_proxy.py"
    name: str | None = "TensorMapWrittenAfterCopy"

    def guard(self, state, problems):
        _kept(state)


@case
class StagedWrittenSource(SyncCase):
    """A copy from a tensor the program writes keeps every copy in place."""

    path: Path = FIXTURES / "passes/sync_staged_kept.py"
    name: str | None = "WrittenSource"

    def guard(self, state, problems):
        _kept(state)


@case
class LoweringNeedsSync(SyncCase):
    """Lowering refuses a program that only the memory analysis has seen.

    ``CpAsyncGemm`` owns the same file, so this case names its module to get its own id.
    """

    path: Path = GEMM
    name: str | None = "SM89_E4M3_GEMM"

    def guard(self, state, problems):
        result = _analyzed(state, analysis=("memory",))
        with pytest.raises(transforms.LoweringError, match="needs the result of analyze"):
            finalize(result)
