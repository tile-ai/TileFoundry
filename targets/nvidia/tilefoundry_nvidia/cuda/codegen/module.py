"""The CUDA kernels of a Module and the device source file that holds them."""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from tilefoundry import codegen
from tilefoundry import target as tilefoundry_target
from tilefoundry.interfaces import valuation
from tilefoundry.ir import core, expr, tir, types
from tilefoundry_nvidia.cuda import target

from .abi import SMEM_BASE_BYTES, check_parameter_names, topology_enumerator
from .emitter import CudaEmitter
from .launcher import CudaLauncherEmitter

TEMPLATES = Path(__file__).parent / "templates"

Geometry = tuple[tuple[int | None, ...], tuple[int | None, ...]]


def preamble(launches, topologies, grid_barrier_state, includes=()) -> str:
    """Specialize the source file for the geometry every Launch of its kernels states.

    *launches* holds the Launch statements of each kernel, by kernel name. *includes* are the
    C++ files that hold function bodies; they come last, so they can use the whole runtime.
    """
    missing = [name for name, stmts in launches.items() if not stmts]
    if missing:
        raise ValueError(f"codegen: no Launch states geometry for {', '.join(missing)}")
    stated = {name: {static_geometry(stmt) for stmt in stmts} for name, stmts in launches.items()}
    distinct = set().union(*stated.values())
    if len(distinct) > 1:
        raise ValueError(
            f"codegen: kernels disagree on launch geometry ({stated}); "
            f"one translation unit runs every kernel in it at one geometry"
        )
    geometry = distinct.pop()
    return codegen.template.render(
        TEMPLATES,
        "cuda_preamble.cu.j2",
        smem_base_bytes=SMEM_BASE_BYTES,
        program_topology=topology_enumerator(topologies[0].name if topologies else "cta"),
        topology_sizes=topology_sizes(geometry),
        dynamic_cta=geometry[0][0] is None,
        grid_barrier_state=grid_barrier_state,
        includes=includes,
    )


def static_geometry(launch) -> Geometry:
    """The grid and the block *launch* states; None where the host computes an extent."""
    extents = tuple(expr.static_dim_value(value) for value in launch.args[1:7])
    return extents[:3], extents[3:]


def topology_sizes(geometry: Geometry) -> list[dict[str, str]]:
    """One unit count per topology: what ``topology_size`` states for this translation unit.

    ``topology_shape`` is derived from these, so a translation unit specializes the counts
    and nothing else. A launch-provided grid has no count here; the runtime
    states that one when it is asked.
    """
    grid, block = geometry
    dims = []
    if all(value is not None for value in grid):
        dims.append({"topology": topology_enumerator("cta"), "count": str(math.prod(grid))})
    elif grid[1:] != (1, 1):
        raise ValueError("codegen: only grid.x may be a host-computed dynamic expression")
    if any(value is None for value in block):
        raise ValueError("codegen: thread topology extents must be compile-time constants")
    dims.append({"topology": topology_enumerator("thread"), "count": str(math.prod(block))})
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


@tilefoundry_target.bind(target.Target, codegen.LinkableFunction)
@dataclass(frozen=True, kw_only=True)
class CudaLinkableFunction(codegen.LinkableFunction):
    """A kernel with the launcher that starts it, and what its source file has to state for it."""

    topologies: tuple[types.Topology, ...]
    grid_barrier: bool
    includes: tuple[str, ...] = ()

    @classmethod
    def create(cls, tgt, ctx, name, symbol, written) -> CudaLinkableFunction:
        fn = ctx.function
        for each in (fn, *fn.variants):
            check_parameter_names(name, each.params)
        kernel, launcher, declaration = (
            emitter.write(fn, symbol=symbol, module=ctx.module)
            for emitter in (CudaEmitter(tgt), CudaLauncherEmitter(tgt), codegen.LauncherEmitter(tgt))
        )
        return cls(
            name=name,
            declaration=declaration.source(),
            definition=f"{kernel.source()}\n{launcher.source()}",
            function=fn,
            signature=codegen.callable_signature(f"{symbol}_launch", fn),
            topologies=ctx.topologies,
            grid_barrier=kernel.grid_barrier,
            includes=tuple(sorted(kernel.includes)),
        )


@tilefoundry_target.bind(target.Target, codegen.LinkableModule)
@dataclass(frozen=True, kw_only=True)
class CudaLinkableModule(codegen.LinkableModule):
    """A device translation unit and the nvcc architecture options that compile it.

    ``load_unit_ids`` names the function that writes the unit id of the card into its
    constant memory, or is None when its topologies do not hold ``gpu``.
    """

    gpu_architecture: str
    gpu_code: tuple[str, ...]
    load_unit_ids: str | None = None

    @classmethod
    def create(cls, tgt, root, functions) -> CudaLinkableModule:
        launches = {id(function.function): [] for function in functions}
        collected = valuation.collect_functions(root)
        for ctx in collected.values():
            for launch in tir.launch.launches(ctx.function):
                launches.get(id(core.resolve(ctx.module, launch.args[0])[1]), []).append(launch)
        load_unit_ids = None
        load = ""
        if any(topology.name == "gpu" for topology in functions[0].topologies):
            path = next(ref.path for ref, ctx in collected.items() if ctx.function is functions[0].function)
            load_unit_ids = f"{codegen.mangle(root, path)}_load_unit_ids"
            load = codegen.template.render(TEMPLATES, "load_unit_ids.cu.j2", name=load_unit_ids)
        return cls(
            target="cuda",
            language="cu",
            load_unit_ids=load_unit_ids,
            preamble=preamble(
                {function.name: launches[id(function.function)] for function in functions},
                functions[0].topologies,
                any(function.grid_barrier for function in functions),
                sorted({path for function in functions for path in function.includes}),
            ) + load,
            functions=functions,
            gpu_architecture=tgt.architecture.gpu_architecture,
            gpu_code=tgt.architecture.gpu_code,
        )

    def link(self, project: "CMakeProject") -> None:
        """Add CUDA source, compiler settings, and package-owned include paths."""
        if shutil.which("nvcc") is None:
            raise RuntimeError("link_module: 'nvcc' not on PATH")
        index = sum(name.startswith("device_") for name in project.sources)
        source = f"device_{index}.cu"
        project.add_source(source, self.source)
        if self.load_unit_ids is not None:
            project.load_unit_ids.append(self.load_unit_ids)
        project.enable_language("CUDA")
        project.include(files(__package__).joinpath("include"), cutlass_include())
        project.append(
            "target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})\n"
            "set_target_properties(${PROJECT_NAME} PROPERTIES\n"
            "  CUDA_ARCHITECTURES OFF\n"
            "  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)\n"
            f"set_source_files_properties({source} PROPERTIES\n"
            "  # Device headers need C++20; older CMake rejects the CUDA20 dialect.\n"
            "  # A per-source option follows the standard flag; nvcc uses the last -std.\n"
            '  COMPILE_OPTIONS "-std=c++20;-Wno-deprecated-gpu-targets;'
            f'--gpu-architecture={self.gpu_architecture};--gpu-code={",".join(self.gpu_code)}")\n'
        )


__all__ = ["CudaLinkableFunction", "CudaLinkableModule", "cutlass_include", "preamble"]
