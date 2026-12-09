"""Cover the CUDA mbarrier definitions and the instructions they emit.

See [tir §2.3](docs/spec/tir.md#23-tir-ops).
"""

from __future__ import annotations

import pytest

from tilefoundry import verifier
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda.ir.tir import sync

_SMEM_BAR = TensorType.from_shape((1,), DType.from_name("i64"), storage="smem")
_GMEM_BAR = TensorType.from_shape((1,), DType.from_name("i64"), storage="gmem")
_PHASE = TensorType.from_shape((), DType.from_name("bool"), storage="rmem")
_COUNT = TensorType.from_shape((), DType.from_name("i32"), storage="rmem")
_REAL = TensorType.from_shape((), DType.from_name("f32"), storage="rmem")


def _pf(op, *operands) -> core.PrimFunction:
    """One call of *op*; an operand given as a type is a parameter, an Expr is passed as is."""
    args = tuple(
        operand if isinstance(operand, expr.Expr) else expr.Var(type=operand, name=f"a{i}")
        for i, operand in enumerate(operands)
    )
    mesh = Mesh((Topology("thread", 32),), Layout((32,), (1,)))
    return core.PrimFunction(
        target=cuda.Target("nvidia.h200_sxm"),
        name="fn",
        params=tuple(arg for arg in args if isinstance(arg, expr.Var)),
        body=core.Sequential(
            body=(
                core.MeshScope(
                    mesh=mesh,
                    binding=expr.Var(name="thread", type=mesh),
                    body=core.Sequential(body=(core.Evaluate(callable=op, args=args),)),
                ),
                core.Return(),
            )
        ),
    )


def test_mbarrier_init_accepts_shared_barrier() -> None:
    verifier.verify_prim_function(_pf(sync.MBarrierInit(arrive_count=1), _SMEM_BAR))


@pytest.mark.parametrize("count", [0, -1])
def test_mbarrier_init_refuses_nonpositive_count(count: int) -> None:
    """A non-positive arrive count is refused."""
    with pytest.raises(expr.VerifyError, match="arrive_count: could not satisfy arrive_count > 0"):
        verifier.verify_prim_function(_pf(sync.MBarrierInit(arrive_count=count), _SMEM_BAR))


def test_mbarrier_invalidate_accepts_shared_barrier() -> None:
    verifier.verify_prim_function(_pf(sync.MBarrierInvalidate(), _SMEM_BAR))


@pytest.mark.parametrize(
    "stated",
    [
        pytest.param(_pf(sync.MBarrierInit(arrive_count=1), _GMEM_BAR), id="init"),
        pytest.param(_pf(sync.MBarrierArriveExpectTx(tx_bytes=16), _GMEM_BAR), id="arrive_expect_tx"),
        pytest.param(_pf(sync.MBarrierWaitParity(), _GMEM_BAR, _PHASE), id="wait_parity"),
        pytest.param(_pf(sync.MBarrierInvalidate(), _GMEM_BAR), id="invalidate"),
    ],
)
def test_mbarrier_refuses_gmem_barrier(stated) -> None:
    """A barrier outside shared memory is refused."""
    with pytest.raises(expr.VerifyError, match="barrier: gmem does not match smem"):
        verifier.verify_prim_function(stated)


def test_expect_tx_accepts_positive_bytes() -> None:
    verifier.verify_prim_function(_pf(sync.MBarrierArriveExpectTx(tx_bytes=4096), _SMEM_BAR))


@pytest.mark.parametrize("tx", [0, -16])
def test_expect_tx_refuses_nonpositive_bytes(tx: int) -> None:
    with pytest.raises(expr.VerifyError, match="tx_bytes: could not satisfy tx_bytes > 0"):
        verifier.verify_prim_function(_pf(sync.MBarrierArriveExpectTx(tx_bytes=tx), _SMEM_BAR))


def test_wait_parity_accepts_shared_barrier() -> None:
    verifier.verify_prim_function(_pf(sync.MBarrierWaitParity(), _SMEM_BAR, _PHASE))


@pytest.mark.parametrize(("phase", "type_"), [(0, _COUNT), (1, _COUNT), (True, _PHASE)])
def test_wait_parity_accepts_constant_parity(phase, type_) -> None:
    verifier.verify_prim_function(
        _pf(sync.MBarrierWaitParity(), _SMEM_BAR, expr.Constant(phase, type=type_))
    )


@pytest.mark.parametrize(("phase", "type_"), [(2, _COUNT), (-1, _COUNT), (1.0, _REAL)])
def test_wait_parity_refuses_constant_outside_parity(phase, type_) -> None:
    """PTX defines parity 0 and 1 only."""
    with pytest.raises(expr.VerifyError, match=f"phase is 0 or 1, got {phase}"):
        verifier.verify_prim_function(
            _pf(sync.MBarrierWaitParity(), _SMEM_BAR, expr.Constant(phase, type=type_))
        )


def test_wait_parity_refuses_integer_computed_at_run_time() -> None:
    """A run-time integer may hold any value; a bool states the parity."""
    with pytest.raises(expr.VerifyError, match="must be a bool"):
        verifier.verify_prim_function(_pf(sync.MBarrierWaitParity(), _SMEM_BAR, _COUNT))
