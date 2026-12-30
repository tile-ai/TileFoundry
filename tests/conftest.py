"""Configure isolated dumps and devices for the test suite.

Each test gets a ``ContextVar``-backed ``Scope`` rooted by file, test, and
xdist worker under gitignored ``test_results``; ``no_dump`` selects a null sink.
On multi-GPU hosts, xdist workers select
devices round-robin before tests touch CUDA, so an unindexed ``"cuda"``
consistently means that worker's device.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import chdir, contextmanager, redirect_stderr, redirect_stdout
from fnmatch import fnmatch
from inspect import signature
from io import StringIO
from pathlib import Path
from types import ModuleType

import pytest


def _prefer_wheel_packages() -> None:
    if venv := os.environ.get("TF_SMOKE_VENV"):
        sys.path[:0] = [str(path) for path in Path(venv).resolve().glob("lib/python*/site-packages")]


def _spread_workers_across_devices() -> None:
    """Rotate the visible cards so each worker gets its default without initializing CUDA."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None or not worker.startswith("gw"):
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        try:
            import torch
        except ImportError:
            return
        cards = [str(index) for index in range(torch.cuda.device_count())]
    else:
        cards = visible.split(",")
    if len(cards) > 1:
        first = int(worker[2:]) % len(cards)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(cards[first:] + cards[:first])


_prefer_wheel_packages()
_spread_workers_across_devices()

_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "test_results"
_SANITIZE = re.compile(r"[^A-Za-z0-9._-]+")
_BUILTIN_TARGETS = pytest.StashKey()

collect_ignore_glob = [] if "LOCAL_RANK" in os.environ else ["*/*/distributed"]


def _worker_id() -> str:
    """The xdist worker, or the card of a torchrun process, that owns this process's dumps."""
    if rank := os.environ.get("LOCAL_RANK"):
        return f"card{rank}"
    return os.environ.get("PYTEST_XDIST_WORKER", "master")


def pytest_configure(config) -> None:
    cache = os.environ.get("TILEFOUNDRY_CACHE_DIR")
    if cache:
        _use_shared_caches(Path(cache), main=not hasattr(config, "workerinput"))
        return
    extensions = Path(config.rootpath) / ".torch_extensions"
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(extensions))
    if hasattr(config, "workerinput"):
        return
    for lock in extensions.glob("*/lock"):
        lock.unlink(missing_ok=True)


def pytest_sessionstart(session: pytest.Session) -> None:
    """Capture the CLI's initial targets before collection imports test providers."""
    from tilefoundry import target

    target.load()
    session.config.stash[_BUILTIN_TARGETS] = target.catalog.snapshot()


def _use_shared_caches(root: Path, *, main: bool) -> None:
    """Reuse compile caches and expire abandoned torch locks in the main process."""
    extensions = Path(os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(root / "torch_extensions")))
    ccache = Path(os.environ.setdefault("CCACHE_DIR", str(root / "ccache")))
    for directory in (extensions, ccache):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CCACHE_BASEDIR", tempfile.gettempdir())
    os.environ.setdefault("CCACHE_NOHASHDIR", "1")
    if shutil.which("ccache"):
        for language in ("CUDA", "CXX"):
            os.environ.setdefault(f"CMAKE_{language}_COMPILER_LAUNCHER", "ccache")
    if main:
        cutoff = time.time() - 30 * 60
        for lock in extensions.glob("*/lock"):
            try:
                if lock.stat().st_mtime < cutoff:
                    lock.unlink()
            except FileNotFoundError:
                pass


def _split_nodeid(nodeid: str) -> tuple[str, str | None]:
    """Return ``(file_stem, test_name_or_none)`` for a pytest nodeid.

    ``tests/e2e/test_mma_runtime.py::test_mma_sm80_16x8x16_bf16_matches_torch_matmul``
    → ``("test_mma_runtime", "mma_sm80_16x8x16_bf16_matches_torch_matmul")``.

    Drops the ``tests/.../`` directory prefix and the ``.py`` suffix from
    the file part, and strips a redundant leading ``test_`` from the test
    name (the file stem already starts with ``test_``). Parametrize
    brackets and other unsafe chars get sanitized to ``_``.
    """
    file_part, sep, test_part = nodeid.partition("::")
    file_stem = _SANITIZE.sub("_", Path(file_part).stem).strip("_")
    if not sep:
        return file_stem, None
    if test_part.startswith("test_"):
        test_part = test_part[len("test_") :]
    safe_test = _SANITIZE.sub("_", test_part).strip("_")
    return file_stem, safe_test


def _dump_relpath(nodeid: str, worker_id: str) -> Path:
    """Map a pytest nodeid to the per-test dump root under ``test_results/``.

    The top-level visible directory is always the pytest file stem. For
    xdist workers other than ``master``, append ``__{worker_id}`` to the
    test leaf to keep different workers isolated without inserting a
    worker directory above the pytest file level.
    """
    file_stem, test_name = _split_nodeid(nodeid)
    if test_name is None:
        return Path(file_stem)
    leaf = test_name if worker_id == "master" else f"{test_name}__{worker_id}"
    return Path(file_stem) / leaf


@pytest.fixture(autouse=True)
def _tilefoundry_dump_scope(request: pytest.FixtureRequest):
    from tilefoundry import dump

    if request.node.get_closest_marker("no_dump") is not None:
        with dump.Scope(dumper=dump.NullDumper, flags=dump.Flags.NONE) as scope:
            yield scope
        return

    test_root = _RESULTS_ROOT / _dump_relpath(request.node.nodeid, _worker_id())
    dumper = dump.FileDumper(test_root)
    with dump.Scope(dumper=dumper, flags=dump.Flags.ALL) as scope:
        yield scope


def _hardware_specs(kinds):
    return {kind.hardware for kind in kinds if kind.hardware is not None}


@contextmanager
def _preserve_targets():
    from tilefoundry import target

    saved = target.catalog.snapshot()
    adopted = {spec: spec.adopted.copy() for spec in _hardware_specs(saved[0].values())}
    try:
        yield
    finally:
        for spec in _hardware_specs(target.registered().values()) | adopted.keys():
            for document in spec.adopted.difference(adopted.get(spec, ())):
                spec.discard(document)
        target.catalog.restore(saved)


@pytest.fixture(autouse=True)
def _restore_target_registry():
    with _preserve_targets():
        yield


@pytest.fixture(scope="session")
def outside(tmp_path_factory) -> Path:
    """A directory outside the checkout for command execution."""
    return tmp_path_factory.mktemp("outside")


def _run_cli(arguments, outside: Path, builtin_targets) -> subprocess.CompletedProcess[str]:
    """Run a CLI invocation with isolated output, targets and provider imports."""
    import tilefoundry
    from tilefoundry import cli, dump, target

    supplied = os.environ.get("TF_SMOKE_VENV")
    venv = Path(supplied).resolve() if supplied else None
    if venv is not None:
        origin = Path(tilefoundry.__file__).resolve()
        if not origin.is_relative_to(venv):
            pytest.fail(f"TF_SMOKE_VENV={venv}: tilefoundry resolved outside the wheel environment: {origin}")

    argv = [str(argument) for argument in arguments]
    stdout, stderr = StringIO(), StringIO()
    modules = sys.modules.copy()
    providers: set[str] = set()
    load = cli.target.load_module

    def load_provider(entry):
        providers.add(entry.key)
        return load(entry)

    with pytest.MonkeyPatch.context() as patch, _preserve_targets(), chdir(outside):
        target.catalog.restore(builtin_targets)
        patch.setattr(cli.target, "load_module", load_provider)
        patch.setattr(cli.target.known_module_targets, "by_module", {})
        if venv is not None:
            patch.setattr(sys, "prefix", str(venv))
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr), dump.Scope(
                dumper=dump.NullDumper, flags=dump.Flags.NONE
            ):
                try:
                    returncode = cli.main(argv)
                except SystemExit as error:
                    if error.code is None or isinstance(error.code, int):
                        returncode = error.code or 0
                    else:
                        print(error.code, file=stderr)
                        returncode = 1
        finally:
            if providers:
                for name in tuple(sys.modules):
                    if any(name == provider or name.startswith(f"{provider}.") for provider in providers):
                        if name in modules:
                            sys.modules[name] = modules[name]
                        else:
                            sys.modules.pop(name, None)
    return subprocess.CompletedProcess(argv, returncode, stdout.getvalue(), stderr.getvalue())


@pytest.fixture
def tf(outside: Path, request: pytest.FixtureRequest):
    """Run one CLI command in this worker with isolated registration and output."""
    return lambda *arguments: _run_cli(arguments, outside, request.config.stash[_BUILTIN_TARGETS])


@contextmanager
def _authored_imports(modules):
    """Keep the test's authored Python types importable while reloading its IR."""
    previous = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class Program(pytest.Item):
    """Execute a program's RUN pipeline inside its pytest worker."""

    def runtest(self):
        from tests import common
        from tilefoundry import dump
        from tilefoundry.interfaces import access
        from tilefoundry.ir.expr import op_registry

        dumper = dump.FileDumper(_RESULTS_ROOT / _dump_relpath(self.nodeid, _worker_id()))
        with (
            tempfile.TemporaryDirectory() as directory,
            _preserve_targets(),
            common._program_scope(self.parent.runs),
            dump.Scope(dumper=dumper, flags=dump.Flags.ALL),
        ):
            temporary = Path(directory) / "tmp"
            for run in self.parent.runs:
                with op_registry.registry.scope(), access.relation_registry.scope():
                    text = ""
                    for command in run.split("|"):
                        text = self.call(command.strip(), text, temporary)

    def call(self, command: str, text: str, temporary: Path) -> str:
        from tests import common
        from tilefoundry import inspection
        from tilefoundry.cli import source
        from tilefoundry.ir import core

        words = shlex.split(command)
        negate = words[0] == "not"
        if negate:
            words.pop(0)
        merged = "2>&1" in words
        words = [word.replace("%s", str(self.path)).replace("%t", str(temporary)) for word in words if word != "2>&1"]
        destination = None
        if ">" in words:
            redirect = words.index(">")
            if redirect != len(words) - 2:
                raise ValueError("redirection must end a command")
            destination = Path(words[-1])
            words = words[:redirect]
        stdout, stderr = StringIO(), StringIO()
        status = 0
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                name, *arguments = words
                if name == "tilefoundry":
                    result = _run_cli(arguments, temporary.parent, self.config.stash[_BUILTIN_TARGETS])
                    status = result.returncode
                    print(result.stdout, end="")
                    print(result.stderr, end="", file=sys.stderr)
                elif name == "diff":
                    from difflib import unified_diff

                    left, right = (Path(argument).read_text() for argument in arguments)
                    if left != right:
                        status = 1
                        print("".join(unified_diff(left.splitlines(True), right.splitlines(True))), end="")
                elif name == "filecheck":
                    from tests._filecheck import check

                    status = check(arguments, text)
                else:
                    functions = {name: getattr(common, name) for name in common.__all__}
                    if name not in functions:
                        raise ValueError(f"unknown function {name!r}; available: {', '.join(sorted(functions))}")
                    positional, keywords, dims = [], {}, []
                    modules = {}
                    call_signature = signature(functions[name])
                    parameters = tuple(call_signature.parameters.values())
                    index = 0
                    while index < len(arguments):
                        argument = arguments[index]
                        if argument.startswith("--"):
                            key = argument[2:].replace("-", "_")
                            parameter = call_signature.parameters.get(key)
                            if parameter is not None and parameter.annotation is bool:
                                keywords[key] = True
                                index += 1
                                continue
                            value = arguments[index + 1]
                            if argument == "--dim":
                                dims.append(value)
                            else:
                                keywords[key] = value
                            index += 2
                        else:
                            parameter = parameters[min(len(positional), len(parameters) - 1)]
                            if parameter.annotation is str:
                                positional.append(argument)
                            else:
                                namespace, selector = source.load_namespace(argument)
                                positional.append(source.select_ir(namespace, selector))
                                module_name = namespace["__name__"]
                                loaded = modules.setdefault(module_name, ModuleType(module_name))
                                for symbol, value in namespace.items():
                                    loaded.__dict__.setdefault(symbol, value)
                            index += 1
                    if dims:
                        keywords["dims"] = source.bind_dims(dims)
                    with _authored_imports(modules):
                        result = functions[name](*positional, **keywords)
                    if isinstance(result, core.Module):
                        print(inspection.as_script(result), end="")
                    elif isinstance(result, str):
                        print(result, end="")
            except Exception as error:
                status = 1
                print(f"{type(error).__name__}: {error}", file=sys.stderr)
        output = stdout.getvalue() + (stderr.getvalue() if merged else "")
        if destination is not None:
            destination.write_text(output)
            output = ""
        if (status == 0) == negate:
            raise AssertionError(f"RUN command failed: {command}\n{stdout.getvalue()}{stderr.getvalue()}")
        return output


class ProgramFile(pytest.File):
    """Collect exactly one test from each program file, requiring explicit RUN directives."""

    def collect(self):
        from scripts import program_test_lint

        text = self.path.read_text()
        self.runs = program_test_lint.RUN.findall(text)
        if not self.runs:
            raise self.CollectError(f"{self.path}: program has no RUN directive")
        item = Program.from_parent(self, name=self.path.stem)
        for requirements in re.findall(r"^\s*# REQUIRES:\s*(.*)$", text, re.MULTILINE):
            for marker in re.split(r"[\s,]+", requirements.strip()):
                item.add_marker(marker)
        yield item


def pytest_collect_file(file_path: Path, parent):
    from scripts import program_test_lint

    if program_test_lint.is_program(file_path):
        standard = parent.session.isinitpath(file_path) or any(
            fnmatch(file_path.name, pattern) for pattern in parent.config.getini("python_files")
        )
        if not standard:
            return ProgramFile.from_parent(parent, path=file_path)


def pytest_pycollect_makemodule(module_path: Path, parent):
    from scripts import program_test_lint

    if program_test_lint.is_program(module_path):
        return ProgramFile.from_parent(parent, path=module_path)
