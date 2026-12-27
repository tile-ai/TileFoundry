"""A program with WGMMA group steps and the async proxy fence builds into one CUDA library."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tilefoundry import cli, codegen, passes
from tilefoundry.ir import expr
from tilefoundry_nvidia.cuda.codegen import module as cuda_module
from tilefoundry_nvidia.cuda.codegen.tir.nn import mma
from tilefoundry_nvidia.cuda.ir.tir.nn import wgmma

CODEGEN = Path(__file__).parents[1] / "fixtures" / "codegen"


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="requires the CUDA compiler")
def test_wgmma_units_build(tmp_path):
    module = cli.load_authored_ir(f"{CODEGEN / 'wgmma_units.py'}:MixedUnits")
    module = passes.default_pipeline(module).run(module)
    linked = codegen.link_module(codegen.build_module(module), workdir=tmp_path, name=module.name)
    assert linked.library_path.is_file()


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="requires the CUDA compiler")
def test_wgmma_instruction_types_cover_atom_range(tmp_path):
    """Every admitted n/dtype/form names a CuTe instruction of the stated width."""
    source = [
        "#include <cute/arch/mma_sm90_gmma.hpp>",
        "#include <cute/arch/mma_sm90_gmma_ext.hpp>",
        "#include <type_traits>",
    ]
    for dtype in (expr.DType.bf16, expr.DType.f16, expr.DType.fp8e4m3):
        for form in wgmma.Form:
            for n in range(8, 257, 8):
                atom = wgmma.Wgmma(n=n, dtype=dtype, form=form)
                name = f"Op_{dtype.name}_{form.name}_{n}"
                source.extend((
                    f"using {name} = {mma.instruction(atom)};",
                    f"static_assert(std::extent_v<{name}::CRegisters> == {n // 2});",
                    f"static_assert(std::extent_v<{name}::ARegisters> == {1 if form is wgmma.Form.SS else 4});",
                ))
    cutlass = cuda_module.cutlass_include()
    path = tmp_path / "instructions.cu"
    path.write_text("\n".join(source) + "\n")
    result = subprocess.run(
        ["nvcc", "-std=c++20", f"-I{cutlass}", "-c", str(path), "-o", str(tmp_path / "instructions.o")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
