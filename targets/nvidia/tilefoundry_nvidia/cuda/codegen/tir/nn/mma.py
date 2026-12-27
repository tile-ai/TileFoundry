"""Emit effect-form matrix multiply-accumulate operations.

SM80/SM89 use the per-lane MMA entry. SM90 uses a CuTe WGMMA instruction,
shared descriptors and the register ordering defined by the atom.
See [runtime §2.6](targets/nvidia/tilefoundry_nvidia/cuda/docs/spec/runtime.md#26-cudaops).
"""
from __future__ import annotations

from tilefoundry import codegen
from tilefoundry.ir import expr
from tilefoundry_nvidia.cuda import target
from tilefoundry_nvidia.cuda.codegen import context
from tilefoundry_nvidia.cuda.ir.tir import nn


def major_arguments(atom):
    """The major modes shared by the instruction type and descriptor builder."""
    return ", ".join(
        f"cute::SM90::GMMA::Major::{atom.bindings[name].name}"
        for name in ("a_major", "b_major")
    )


def instruction(atom):
    """The complete CuTe operation type, including its dtype, form and majors."""
    values = atom.bindings
    suffix = values["form"].value
    if values["dtype"] is expr.DType.fp8e4m3:
        return f"cute::SM90::GMMA::MMA_64x{values['n']}x32_F32E4M3E4M3_{suffix}_TN<>"
    dtype = {expr.DType.bf16: "BF16", expr.DType.f16: "F16"}[values["dtype"]]
    return f"cute::SM90::GMMA::MMA_64x{values['n']}x16_F32{dtype}{dtype}_{suffix}<{major_arguments(atom)}>"


@codegen.register(target.Target, nn.TiledMma)
def emit(stmt, ctx: context.Context) -> None:
    acc, lhs, rhs = stmt.args[:3]
    atom = stmt.callable.atom
    if isinstance(atom, nn.wgmma.Wgmma):
        ctx.emit_call(f"tilefoundry::ops::wgmma<{instruction(atom)}, {major_arguments(atom)}>", lhs, rhs, acc)
        return
    if not isinstance(atom, (nn.sm80_mma.Mma, nn.sm89_mma.Mma)):
        raise RuntimeError(
            f"tir.cuda.nn.TiledMma: no codegen handler for atom {expr.get_registered_name(atom)}"
        )
    ctx.emit_call("tilefoundry::ops::mma", lhs, rhs, acc)


__all__ = ["instruction"]
