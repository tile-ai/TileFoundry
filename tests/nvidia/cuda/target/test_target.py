"""What a Target validates about a program, and how codegen groups by one.

What a Target validates about a program, and how codegen groups by one.

The composed hardware facts themselves -- which documents a default target
resolves, and which limits belong to the architecture rather than the device --
are asserted where those facts are installed. What is left here is what a Target
is asked during a compilation.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from tests.core.target.test_target import _provider_target
from tilefoundry import CompilerOptions, build, cli, jit, target
from tilefoundry.dsl import *
from tilefoundry.ir import core, expr, tir, types
from tilefoundry_nvidia import cuda
from tilefoundry_nvidia.cuda import target as cuda_target
from tilefoundry_nvidia.cuda.ir.tir import memory, nn

PLACED = Path(__file__).parents[1] / "analysis"
_WGMMA = nn.TiledMma(
    atom=nn.Wgmma(
        n=64,
        dtype=expr.DType.bf16,
        form=nn.Form.SS,
        a_major=nn.wgmma.Major.K,
        b_major=nn.wgmma.Major.K,
    )
)


@pytest.mark.parametrize(
    "op,operand,alignments",
    (
        (memory.CopyAsyncTensor(), "dst", (128, 128, 1024)),
        (memory.CopyAsyncTensorTx(), "dst", (128, 128, 1024)),
        (memory.CopyAsyncTensorTx(), "barrier", (1, 1, 1)),
        (memory.CopyReduceAsyncTensor(), "src", (128, 128, 1024)),
        (_WGMMA, "lhs", (16, 16, 1024)),
        (_WGMMA, "rhs", (16, 16, 1024)),
        (_WGMMA, "acc", (1, 1, 1)),
        (memory.CopyAsyncBulk(), "dst", (16, 16, 16)),
        (memory.CopyAsyncBulk(), "barrier", (1, 1, 1)),
        (tir.memory.Copy(), "dst", (1, 1, 1)),
    ),
)
@pytest.mark.parametrize("swizzle_index", range(3))
def test_instruction_alignment_depends_on_operand_memory(op, operand, alignments, swizzle_index):
    layout = types.Layout((64, 64))
    swizzle = (None, types.Swizzle(0, 3, 3), types.Swizzle(3, 3, 3))[swizzle_index]
    if swizzle is not None:
        layout = types.ComposedLayout(swizzle, 0, layout)
    for storage in (expr.StorageKind.SMEM, expr.StorageKind.GMEM, expr.StorageKind.RMEM):
        held = types.TensorType((64, 64), expr.DType.bf16, layout, storage)
        query = target.AlignmentQuery(op, operand, held)
        actual = cuda.Target("nvidia.h200_sxm").get_facts(target.AddressAlignmentFacts, query)
        assert actual.bytes == (
            alignments[swizzle_index] if storage is expr.StorageKind.SMEM else 1
        )


class ExternalCudaTarget(cuda.Target):
    name = "tests.core.target.external_cuda"


def test_cuda_projects_cta_rates() -> None:
    """One CTA's share of the float and memory peaks, and its own services.

    The float and bandwidth numbers are the device peaks divided among the SMs.
    The services are not a division of anything: no device-wide integer or
    predicate peak is published, so each is stated per CTA in the hardware table
    and arrives unchanged.
    """
    tgt = cuda.Target("nvidia.h200_sxm")
    device = tgt.get_facts(target.ThroughputFacts)
    services = tgt.get_facts(target.PerformanceServiceFacts)

    assert services.topology == "cta"
    assert dict(services.unit_flops) == {
        dtype: rate // tgt.device.sm_count for dtype, rate in device.peak_flops_per_second
    }
    assert dict(services.unit_bandwidth) == {
        device.bandwidth_level: (tgt.device.hbm_bandwidth_bytes_per_second // tgt.device.sm_count),
        "smem": (
            tgt.architecture.shared_memory_bandwidth_bytes_per_clock_per_sm * tgt.device.sm_clock_hz
        ),
    }
    assert dict(services.unit_ops) == dict(tgt.device.service_ops_per_second)
    assert all(rate > 0 for _kind, rate in services.unit_ops)


def test_registration_rejects_invalid_providers() -> None:
    inherited = type(
        "InheritedTarget",
        (cuda.Target,),
        {"__module__": "tests.providers.inherited"},
    )
    empty = _provider_target("tests.providers.empty", "EmptyTarget", "")

    with pytest.raises(ValueError, match="declare a class-level"):
        target.register(inherited)
    with pytest.raises(ValueError, match="non-empty"):
        target.register(empty)
    with pytest.raises(TypeError, match="Target subclass"):
        target.register(object)
    with pytest.raises(TypeError, match="Target subclass"):
        target.register("tests.core.target.argument")

    owner = _provider_target("tests.providers.owner", "OwnedTarget", "tests.core.target.conflict")
    claimant = _provider_target(
        "tests.providers.claimant", "ClaimantTarget", "tests.core.target.conflict"
    )
    target.register(owner)
    with pytest.raises(ValueError, match="already owned.*cannot register"):
        target.register(claimant)


def test_target_preserves_the_declared_instance() -> None:
    tgt = cuda.Target("nvidia.h200_sxm")
    module = core.Module("exact", (), target=tgt)

    assert module.target is tgt
    assert module.resolve_target() is tgt


def test_topology_extent_checks_resource_facts() -> None:
    """A declared extent is validated against the level's own resource fact.

    A declared extent is validated against the level's own resource fact: a
    grid may be far wider than the machine's SMs and a block may not exceed the
    threads one supports. A symbolic extent is explicit but deferred until the
    program's dimensions are resolved.
    """
    tgt = cuda.Target("nvidia.h200_sxm")
    tgt.validate_program_topology(Topology("cta", 132))
    tgt.validate_program_topology(Topology("cta", 310_000))
    tgt.validate_program_topology(Topology("thread", 1024))
    tgt.validate_program_topology(Topology("cta", DimVar("ctas", 1, 310_000)))
    ExternalCudaTarget("nvidia.h200_sxm").validate_program_topology(Topology("thread", 1024))
    with pytest.raises(ValueError, match="must be positive"):
        tgt.validate_program_topology(Topology("cta", 0))
    with pytest.raises(ValueError, match="1 <= extent <= 1024") as error:
        tgt.validate_program_topology(Topology("thread", 1025))
    assert str(error.value) == (
        "cuda.Target: topology 'thread' extent 1025 must satisfy 1 <= extent <= 1024"
    )
    assert len(str(error.value)) < 120


def test_target_conflict_summaries_stable() -> None:
    function = cli.load_authored_ir(f"{PLACED / 'rmsnorm.py'}:RmsnormModule").entry_function()
    declared_target = cuda.Target("nvidia.h200_sxm")
    explicit_target = cuda.Target(
        "nvidia.h200_sxm",
        architecture=replace(
            cuda.Target.hardware.resolve(cuda_target.SM90_ID).value, name="sm_90_alt"
        ),
    )
    module_value = core.Module(
        name="conflicting_targets",
        functions=(function,),
        entry=function.name,
        target=declared_target,
    )

    for invoke, operation in (
        (lambda: build(module_value, target=explicit_target), "build"),
        (
            lambda: jit(
                module_value,
                target=declared_target,
                options=CompilerOptions(target=explicit_target),
            ),
            "jit",
        ),
    ):
        with pytest.raises(ValueError, match=f"tilefoundry.{operation}") as error:
            invoke()
        assert "cuda.Target" in str(error.value)
        assert "architecture=" not in str(error.value)
        assert "device=" not in str(error.value)
        assert len(str(error.value)) < 220


def test_cuda_target_registered() -> None:
    assert {"cuda"} <= target.registered().keys()
