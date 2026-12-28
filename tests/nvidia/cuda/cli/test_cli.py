from __future__ import annotations

import json
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

from tests.core.cli._targets import listed_identities
from tilefoundry import cli

_SMOKE_TARGET = Path(__file__).parents[1] / "installed" / "smoke_target"
FIXTURES = Path(__file__).parents[1] / "Inputs"


def _copy(source: Path, destination: Path) -> Path:
    destination.write_bytes(source.read_bytes())
    return destination


def test_analyze_reports_its_timeout(tmp_path, monkeypatch, capsys) -> None:
    """A timeout in an unrelated authored statement still interrupts the selection."""
    source = FIXTURES.parent / "cli/Inputs/neighbours.py"
    slow_source = tmp_path / "slow.py"
    slow_source.write_text("from time import sleep\nsleep(2)\n" + source.read_text())
    report = tmp_path / "report.txt"
    with monkeypatch.context() as patch:
        patch.setattr(cli.analyze, "ANALYSIS_TIMEOUT_SECONDS", 1.0)
        assert cli.main(["analyze", f"{slow_source}:Sound", str(report)]) == 1
    captured = capsys.readouterr()
    assert captured.err == "tilefoundry: error: analysis too complex, timed out after 1s\n"
    assert not captured.out
    assert not report.exists()
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)

    assert cli.main(["analyze", f"{source}:Sound", str(report)]) == 0
    assert report.is_file()
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


def test_models_source_names_checkout_directory(capsys) -> None:
    assert cli.main(["models", "qwen3_1_7b", "--source"]) == 0
    source = capsys.readouterr()
    assert Path(source.out.splitlines()[0]).is_dir()
    assert not source.err
    assert "manifest" not in source.out


def test_target_list_shows_identities(
    capsys, monkeypatch
) -> None:
    identities = listed_identities(capsys, monkeypatch)
    assert {
        "cpu",
        "nvidia.b200_sxm",
        "nvidia.h200_sxm",
    } < set(identities)


def test_persisted_targets_drive_commands(tf, tmp_path) -> None:
    registry = tmp_path / "registry.toml"
    default = cli.target.registry_path()
    default_before = default.read_bytes() if default.exists() else None
    architecture = _copy(
        _SMOKE_TARGET / "hw" / "vendor_sm70.toml",
        tmp_path / "vendor_sm70.toml",
    )
    device = _copy(
        _SMOKE_TARGET / "hw" / "vendor_v100_sxm2_32gb.toml",
        tmp_path / "vendor_v100_sxm2_32gb.toml",
    )
    provider = _copy(
        Path(__file__).parents[3]
        / "core"
        / "target"
        / "Inputs"
        / "vendor_npu"
        / "__init__.py",
        tmp_path / "vendor_npu.py",
    )

    added_architecture = tf("--registry", registry, "target", "add", "--document", str(architecture))
    assert added_architecture.returncode == 0, added_architecture.stderr
    assert "vendor.sm70" in added_architecture.stdout
    added_device = tf("--registry", registry, "target", "add", "--document", str(device))
    assert added_device.returncode == 0, added_device.stderr
    assert 'cuda.Target("vendor.v100_sxm2_32gb")' in added_device.stdout
    added_provider = tf("--registry", registry, "target", "add", str(provider))
    assert added_provider.returncode == 0, added_provider.stderr
    assert "VendorNpuTarget()" in added_provider.stdout
    assert "executed on every tilefoundry run" in added_provider.stdout

    stored = tomllib.loads(registry.read_text(encoding="utf-8"))
    assert [item["source"] for item in stored["document"]] == [
        str(architecture),
        str(device),
    ]
    assert stored["module"] == [{"source": str(provider)}]
    assert all(len(item["digest"]) == 64 for item in stored["document"])

    listed = tf("--registry", registry, "target", "list")
    assert listed.returncode == 0, listed.stderr
    assert 'cuda.Target("vendor.v100_sxm2_32gb")' in listed.stdout
    assert "VendorNpuTarget()" in listed.stdout
    assert "identity: vendor.v100_sxm2_32gb   added" in listed.stdout
    assert "identity: vendor.npu   added" in listed.stdout
    assert "Added to this environment:" in listed.stdout
    assert "from vendor_npu import VendorNpuTarget" in listed.stdout

    reconstructed = subprocess.run(
        [
            sys.executable,
            "-c",
            "namespace = {}\n"
            "exec('from vendor_npu import VendorNpuTarget', namespace)\n"
            "target = eval('VendorNpuTarget()', namespace)\n"
            "assert target.identity == 'vendor.npu'\n",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reconstructed.returncode == 0, reconstructed.stderr

    alternate_provider = tmp_path / "alternate" / provider.name
    alternate_provider.parent.mkdir()
    _copy(provider, alternate_provider)
    duplicate_module_name = tf("--registry", registry, "target", "add", str(alternate_provider))
    assert duplicate_module_name.returncode == 1
    assert "module name 'vendor_npu' is already added from" in duplicate_module_name.stderr
    assert str(provider) in duplicate_module_name.stderr
    assert str(alternate_provider) not in registry.read_text(encoding="utf-8")

    shown = tf("--registry", registry, "target", "show", "vendor.v100_sxm2_32gb")
    assert shown.returncode == 0, shown.stderr
    assert "architecture: vendor.sm70" in shown.stdout
    assert "device: vendor.v100_sxm2_32gb" in shown.stdout
    assert shown.stdout.count("  digest: ") == 2

    analyzed_npu = tf(
        "--registry", registry,
        "analyze",
        f"{FIXTURES.parent / 'cli/Inputs/registered_npu_source.py'}:Model",
        "--compute-cost",
        "--memory",
        "--roofline",
        str(tmp_path / "npu.json"),
        "--json",
    )
    assert analyzed_npu.returncode == 0, analyzed_npu.stderr
    assert analyzed_npu.stdout == ""
    assert json.loads((tmp_path / "npu.json").read_text(encoding="utf-8"))["target"] == "vendor.npu"
    analyzed_cuda = tf(
        "--registry", registry,
        "analyze",
        f"{FIXTURES.parent / 'cli/Inputs/registered_cuda_source.py'}:Model",
        "--compute-cost",
        str(tmp_path / "cuda.json"),
        "--json",
    )
    assert analyzed_cuda.returncode == 0, analyzed_cuda.stderr
    assert analyzed_cuda.stdout == ""
    assert (
        json.loads((tmp_path / "cuda.json").read_text(encoding="utf-8"))["target"]
        == "vendor.v100_sxm2_32gb"
    )

    removed_module = tf("--registry", registry, "target", "remove", "vendor.npu")
    assert removed_module.returncode == 0, removed_module.stderr
    assert "identities: ['vendor.npu']" in removed_module.stdout
    removed_device = tf("--registry", registry, "target", "remove", "vendor.v100_sxm2_32gb")
    assert removed_device.returncode == 0, removed_device.stderr
    after = tf("--registry", registry, "target", "list")
    assert after.returncode == 0, after.stderr
    assert "VendorNpuTarget()" not in after.stdout
    assert 'cuda.Target("vendor.v100_sxm2_32gb")' not in after.stdout

    if default_before is None:
        assert not default.exists()
    else:
        assert default.read_bytes() == default_before


def test_registration_isolates_bad_entries(tf, tmp_path, monkeypatch) -> None:
    source_architecture = (_SMOKE_TARGET / "hw" / "vendor_sm70.toml").read_text(encoding="utf-8")
    source_device = (_SMOKE_TARGET / "hw" / "vendor_v100_sxm2_32gb.toml").read_text(
        encoding="utf-8"
    )

    missing_registry = tmp_path / "missing-registry.toml"
    missing_device = tmp_path / "missing_architecture.toml"
    missing_device.write_text(
        source_device.replace("vendor.sm70", "vendor.absent_sm70"),
        encoding="utf-8",
    )
    missing = tf(
        "--registry", missing_registry,
        "target",
        "add",
        "--document",
        str(missing_device),
    )
    assert missing.returncode == 1
    assert "needs architecture 'vendor.absent_sm70'; add it first" in missing.stderr
    assert not missing_registry.exists()

    registry = tmp_path / "registry.toml"
    architecture = tmp_path / "vendor_sm70.toml"
    architecture.write_text(source_architecture, encoding="utf-8")
    first = tf("--registry", registry, "target", "add", "--document", str(architecture))
    assert first.returncode == 0, first.stderr
    duplicate = tf("--registry", registry, "target", "add", "--document", str(architecture))
    assert duplicate.returncode == 1
    assert "hardware document 'vendor.sm70' is already registered" in duplicate.stderr

    shadow_dir = tmp_path / "shadow"
    shadow_dir.mkdir()
    json_provider = _copy(FIXTURES.parent / "cli" / "Inputs" / "target_plugins/shadow/json.py", shadow_dir / "json.py")
    shadowed = tf(
        "--registry", tmp_path / "shadow-registry.toml",
        "target",
        "add",
        str(json_provider),
    )
    assert shadowed.returncode == 1
    assert "module name 'json' is already taken by" in shadowed.stderr
    assert "json/__init__.py" in shadowed.stderr
    assert not (tmp_path / "shadow-registry.toml").exists()

    collision_provider = _copy(FIXTURES.parent / "cli" / "Inputs" / "target_plugins/collision.py", tmp_path / "collision.py")
    collision = tf("--registry", registry, "target", "add", str(collision_provider))
    assert collision.returncode == 1
    assert "target identity 'nvidia.h200_sxm' is already occupied by" in collision.stderr
    assert 'cuda.Target("nvidia.h200_sxm")' in collision.stderr
    stored = tomllib.loads(registry.read_text(encoding="utf-8"))
    assert "module" not in stored

    named_provider = _copy(FIXTURES.parent / "cli" / "Inputs" / "target_plugins/named_provider.py", tmp_path / "named_provider.py")
    named_registry = tmp_path / "named-registry.toml"
    monkeypatch.syspath_prepend(str(tmp_path))
    named = tf("--registry", named_registry, "target", "add", "named_provider")
    assert named.returncode == 0, named.stderr
    assert "NamedTarget()" in named.stdout
    named_stored = tomllib.loads(named_registry.read_text(encoding="utf-8"))
    assert named_stored == {"module": [{"name": "named_provider"}]}
    named_list = tf("--registry", named_registry, "target", "list")
    assert named_list.returncode == 0, named_list.stderr
    assert "identity: vendor.named   added" in named_list.stdout
    _copy(FIXTURES.parent / "cli" / "Inputs" / "target_plugins/changed_provider.py", named_provider)
    named_removed = tf("--registry", named_registry, "target", "remove", "named_provider")
    assert named_removed.returncode == 0, named_removed.stderr
    assert "module 'named_provider' failed: provider changed" in named_removed.stderr
    assert "identities: []" in named_removed.stdout

    bad_architecture = tmp_path / "vendor_bad_sm70.toml"
    bad_architecture.write_text(
        source_architecture.replace('id = "vendor.sm70"', 'id = "vendor.bad_sm70"'),
        encoding="utf-8",
    )
    good_device = tmp_path / "vendor_v100_sxm2_32gb.toml"
    good_device.write_text(source_device, encoding="utf-8")
    added_bad = tf("--registry", registry, "target", "add", "--document", str(bad_architecture))
    assert added_bad.returncode == 0, added_bad.stderr
    added_good = tf("--registry", registry, "target", "add", "--document", str(good_device))
    assert added_good.returncode == 0, added_good.stderr
    bad_architecture.write_text(
        bad_architecture.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    listed = tf("--registry", registry, "target", "list")
    assert listed.returncode == 0
    assert "document 'vendor.bad_sm70' content changed" in listed.stderr
    assert 'cuda.Target("vendor.v100_sxm2_32gb")' in listed.stdout
    analyzed = tf(
        "--registry", registry,
        "analyze",
        f"{FIXTURES.parent / 'cli/Inputs/registered_cuda_source.py'}:Model",
        "--compute-cost",
        str(tmp_path / "repaired.json"),
        "--json",
    )
    assert analyzed.returncode == 0
    assert "document 'vendor.bad_sm70' content changed" in analyzed.stderr
    assert analyzed.stdout == ""
    assert (
        json.loads((tmp_path / "repaired.json").read_text(encoding="utf-8"))["target"]
        == "vendor.v100_sxm2_32gb"
    )

    repaired = tf("--registry", registry, "target", "add", "--document", str(bad_architecture))
    assert repaired.returncode == 0, repaired.stderr
    repaired_list = tf("--registry", registry, "target", "list")
    assert repaired_list.returncode == 0, repaired_list.stderr
    assert "vendor.bad_sm70" in repaired_list.stdout
