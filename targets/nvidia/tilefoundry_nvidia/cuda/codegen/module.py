"""CUDA preamble and compilation settings for one device translation unit."""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from tilefoundry import codegen
from tilefoundry.ir import expr

from .abi import ALLOCATION_BYTES, topology_enumerator
from .templates import render

Geometry = tuple[tuple[object, object, object], tuple[object, object, object]]


def preamble(kernels, launches, topology_domains, grid_barrier_state) -> str:
    """Specialize the source file for the launch geometry its kernels share."""
    by_kernel = {}
    for fn in kernels:
        geometry = launches.get(id(fn))
        if geometry is None:
            raise ValueError(
                f"emit_cuda_module: nothing launches {fn.name!r}, so no call "
                f"states the geometry its unit runs at"
            )
        by_kernel[fn.name] = geometry
    distinct = set(by_kernel.values())
    if len(distinct) > 1:
        raise ValueError(
            f"emit_cuda_module: kernels disagree on launch geometry ({by_kernel}); "
            f"one translation unit runs every kernel in it at one geometry"
        )
    geometry = distinct.pop()
    topologies = topology_domains[id(kernels[0])].topologies
    return render(
        "cuda_preamble.cu.j2",
        allocation_bytes=ALLOCATION_BYTES,
        program_topology=topology_enumerator(topologies[0].name if topologies else "cta"),
        topology_sizes=topology_sizes(geometry),
        dynamic_cta=expr.static_dim_value(geometry[0][0]) is None,
        grid_barrier_state=grid_barrier_state,
    )


def topology_sizes(geometry: Geometry) -> list[dict[str, str]]:
    """One unit count per topology: what ``topology_size`` states for this translation unit.

    ``topology_shape`` is derived from these, so a translation unit specializes the counts
    and nothing else. A launch-provided grid has no count here; the runtime
    states that one when it is asked.
    """
    grid, block = geometry
    dims = []
    static_grid = tuple(expr.static_dim_value(value) for value in grid)
    if all(value is not None for value in static_grid):
        dims.append({"topology": topology_enumerator("cta"), "count": str(math.prod(static_grid))})
    elif static_grid[1:] != (1, 1):
        raise ValueError("codegen: only grid.x may be a host-computed dynamic expression")
    static_block = tuple(expr.static_dim_value(value) for value in block)
    if any(value is None for value in static_block):
        raise ValueError("codegen: thread topology extents must be compile-time constants")
    dims.append({"topology": topology_enumerator("thread"), "count": str(math.prod(static_block))})
    return dims


def cutlass_include() -> Path:
    configured = os.environ.get("TILEFOUNDRY_CUTLASS_INCLUDE")
    if configured is not None:
        path = Path(configured).resolve()
        if not path.is_dir():
            raise RuntimeError(f"TILEFOUNDRY_CUTLASS_INCLUDE={configured!r} is not a directory")
        return path
    checked = tuple(
        parent / "third_party/cutlass/include" for parent in Path(__file__).resolve().parents
    )
    for path in checked:
        if path.is_dir():
            return path
    raise RuntimeError(
        "TILEFOUNDRY_CUTLASS_INCLUDE is not set; no local CUTLASS directory found; checked: "
        + ", ".join(map(str, checked))
    )


@dataclass(frozen=True, kw_only=True)
class CudaLinkableModule(codegen.LinkableModule):
    """A device translation unit and the nvcc architecture options that compile it."""

    gpu_architecture: str
    gpu_code: tuple[str, ...]

    def link(self, project: "CMakeProject") -> None:
        """Add CUDA source, compiler settings, and package-owned include paths."""
        if shutil.which("nvcc") is None:
            raise RuntimeError("link_modules: 'nvcc' not on PATH")
        index = sum(name.startswith("device_") for name in project.sources)
        source = f"device_{index}.cu"
        project.add_source(source, self.source)
        project.enable_language("CUDA")
        project.include(files(__package__).joinpath("include"), cutlass_include())
        project.append(
            "set_target_properties(${PROJECT_NAME} PROPERTIES\n"
            "  CUDA_ARCHITECTURES OFF\n"
            "  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)\n"
            f"set_source_files_properties({source} PROPERTIES\n"
            "  # Device headers need C++20; older CMake rejects the CUDA20 dialect.\n"
            "  # A per-source option follows the standard flag; nvcc uses the last -std.\n"
            '  COMPILE_OPTIONS "-std=c++20;-Wno-deprecated-gpu-targets;'
            f'--gpu-architecture={self.gpu_architecture};--gpu-code={",".join(self.gpu_code)}")\n'
        )


__all__ = ["CudaLinkableModule", "preamble"]
