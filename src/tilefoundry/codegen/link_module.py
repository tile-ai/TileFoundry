"""Generate and link a Module tree through its targets' build services."""

from __future__ import annotations

import shutil
import subprocess
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

from tilefoundry import dump, utils

from . import template
from .linkable_module import LinkableModule
from .linked_function import LinkedFunction
from .linked_module import LinkedModule

tvm_ffi = utils.LazyModule("tvm_ffi")


class CMakeProject:
    """One shared project with target-independent build, dump, and link behavior."""

    snapshots: ClassVar[dict[tuple[str, tuple[str, ...]], tuple[Path, TemporaryDirectory[str]]]] = {}

    def __init__(self, workdir: str | Path, lib_name: str) -> None:
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.lib_name = lib_name
        self.host_cxx = "g++"
        self.sources: dict[str, str] = {}
        self.languages: list[str] = []
        self.includes: list[str] = []
        self.appended: list[str] = []
        self.load_unit_ids: list[str] = []

    def add_source(self, name: str, text: str) -> None:
        """Write one translation unit under its unique project-relative name."""
        if name in self.sources:
            raise ValueError(f"CMakeProject: duplicate source {name!r}")
        (self.workdir / name).write_text(text)
        self.sources[name] = text

    def enable_language(self, language: str) -> None:
        """Add one language to the CMake project."""
        if language != "CXX" and language not in self.languages:
            self.languages.append(language)

    def use_host_compiler(self, compiler: str) -> None:
        """Compile host sources with *compiler* instead of ``g++``."""
        self.host_cxx = compiler

    def include(self, *dirs) -> None:
        """Add include directories without repeating an existing path."""
        for directory in dirs:
            path = str(directory)
            if path not in self.includes:
                self.includes.append(path)

    def append(self, cmake_text: str) -> None:
        """Append target-owned commands after the shared library declaration."""
        self.appended.append(cmake_text)

    def seed_build(self, key: tuple[str, tuple[str, ...]], build_dir: Path) -> None:
        """Copy a snapshot, relocating its source path and the build path under it."""
        snapshot = self.snapshots.get(key)
        if snapshot is None:
            return
        source_dir, directory = snapshot
        shutil.copytree(directory.name, build_dir)
        cache = build_dir / "CMakeCache.txt"
        cache.write_text(cache.read_text().replace(str(source_dir), str(build_dir.parent)))

    def save_build(self, key: tuple[str, tuple[str, ...]], build_dir: Path) -> None:
        """Publish one complete snapshot per toolchain and discard losing copies."""
        if key in self.snapshots:
            return
        directory = TemporaryDirectory(prefix="tilefoundry-cmake-")
        shutil.copytree(build_dir, directory.name, dirs_exist_ok=True)
        snapshot = (build_dir.parent, directory)
        if self.snapshots.setdefault(key, snapshot) is not snapshot:
            directory.cleanup()

    def build(self, functions: tuple[LinkedFunction, ...]) -> LinkedModule:
        """Configure and build this project once, returning its library and exports."""
        for tool in ("cmake", self.host_cxx):
            if shutil.which(tool) is None:
                raise RuntimeError(f"link_module: {tool!r} not on PATH")
        self.include(
            files("tilefoundry.runtime").joinpath("include"),
            Path(tvm_ffi.__file__).resolve().parent / "include",
        )
        cmake_text = template.render(
            Path(__file__).parent / "templates/cmake", "CMakeLists.txt.j2", name=self.lib_name, includes=self.includes, appended=self.appended,
            languages=self.languages, sources=self.sources,
        )
        (self.workdir / "CMakeLists.txt").write_text(cmake_text)
        source_dir = self.workdir.resolve()
        build_dir = source_dir / "build"
        key = (self.host_cxx, tuple(self.languages))
        fresh = not build_dir.exists()
        if fresh:
            self.seed_build(key, build_dir)
        configure_cmd = [
            "cmake", "-G", "Ninja", "-S", str(source_dir), "-B", str(build_dir),
            f"-DCMAKE_CXX_COMPILER={self.host_cxx}",
        ]
        build_cmd = ["cmake", "--build", str(build_dir), "--verbose"]
        lib = self.workdir / "build" / f"lib{self.lib_name}.so"
        with dump.Scope("build"):
            dump.dump("CMakeLists.txt", cmake_text, dump.Flags.BUILD_LOG)
            for name, source in self.sources.items():
                dump.dump(f"module.{name}", source, dump.Flags.BUILD_LOG)
            for step, cmd in (("cmake-configure", configure_cmd), ("cmake-build", build_cmd)):
                dump.dump(f"{step}.cmd.txt", " ".join(cmd) + "\n", dump.Flags.BUILD_LOG)
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                dump.dump(f"{step}.stdout", proc.stdout, dump.Flags.BUILD_LOG)
                dump.dump(f"{step}.stderr", proc.stderr, dump.Flags.BUILD_LOG)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"link_module: {step} failed (rc={proc.returncode})\n"
                        f"cmd: {' '.join(cmd)}\n"
                        f"stdout:\n{proc.stdout}\n"
                        f"stderr:\n{proc.stderr}"
                    )
                if step == "cmake-configure" and fresh:
                    self.save_build(key, build_dir)
        if not lib.exists():
            raise RuntimeError(f"link_module: cmake build did not produce {lib}")
        return LinkedModule(
            library_path=lib,
            source="\n".join(f"// {name}\n{source}" for name, source in self.sources.items()),
            functions=functions,
        )


def link_module(modules: tuple[LinkableModule, ...], *, workdir: str | Path, name: str) -> LinkedModule:
    """Let each linkable join one project, then build the shared library and state its exports."""
    exported = tuple(function for module in modules for function in module.functions if function.exported)
    if not exported:
        raise ValueError(f"codegen: {name!r} exports no function")
    project = CMakeProject(workdir, name)
    for module in modules:
        module.link(project)
    target = exported[0].function.target
    return target.resolve(LinkedModule, project, tuple(target.resolve(LinkedFunction, each) for each in exported))


__all__ = ["CMakeProject", "link_module"]
